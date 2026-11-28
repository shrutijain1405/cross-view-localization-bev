import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from aeromatch.eval.metrics import distribution, same_cell_hits, summarize, trajectory_metrics, MetricsRecorder
from aeromatch.eval.protocol import PeriodicSchedule, temporal_windows, relative_motion
from aeromatch.models.ground_networks import BEVLiftNet


class ReadinessTests(unittest.TestCase):
    def samples(self, indexes, jitter=0.0):
        return [{"source_index": i, "image_timestamp": 1000+i/10+jitter*((i%3)-1), "traj_num": 0} for i in indexes]

    def test_overlapping_windows_and_cadence(self):
        windows = list(temporal_windows(self.samples(range(28)), 8, 5))
        self.assertEqual([w["source_index"].tolist() for w in windows[:3]], [list(range(8)),list(range(2,10)),list(range(4,12))])
        np.testing.assert_allclose(np.diff([float(w["image_timestamp"][-1]) for w in windows]), 0.2)
        jittered = list(temporal_windows(self.samples(range(28), 0.0004), 8, 5))
        self.assertEqual([int(w["source_index"][-1]) for w in jittered], list(range(7,28,2)))

    def test_no_partial_or_discontinuous_windows(self):
        windows = list(temporal_windows(self.samples(list(range(10))+list(range(12,24))), 8, 5))
        self.assertTrue(all(len(w["source_index"]) == 8 for w in windows))
        self.assertTrue(all(torch.all(torch.diff(w["source_index"]) == 1) for w in windows))
        self.assertEqual([w["segment_id"] for w in windows], [0,0,1,1,1])

    def test_timestamp_gps_schedule(self):
        schedule = PeriodicSchedule(10)
        timestamps = 1000+np.arange(151)*0.2
        resets = [t for t in timestamps if schedule.due(t)]
        np.testing.assert_allclose(resets, [1000,1010,1020,1030])
        with self.assertRaises(ValueError):
            schedule.due(1020)

    def test_motion_not_double_counted(self):
        previous = np.array([0,0,0,0,0,0,1.0])
        total = np.zeros(3)
        for position in (7,9,11,13):
            current = previous.copy()
            current[0] = position
            delta, rotation = relative_motion(previous,current)
            total += delta
            previous = current
        np.testing.assert_allclose(total, [13,0,0])

    def test_invalid_depth_features_are_excluded(self):
        model = BEVLiftNet.__new__(BEVLiftNet)
        nn.Module.__init__(model)
        model.device = "cpu"
        model.feat_viz = None
        model.img_feat_size = 1
        model.grid_size_pix = torch.tensor([32,32,16])
        model.voxel_res = torch.ones(3)
        model.marginalize_height = "None"
        model.fe = SimpleNamespace(get_feature_maps=lambda x, size: torch.ones((1,1,2,3)))
        robot = SimpleNamespace(get_P=lambda *args: (np.eye(3),np.eye(4),np.eye(4)))
        image = torch.ones(1,1,3,2,3)
        depth = torch.tensor([[[0.0, float("nan"), float("inf")], [-1.0,0.0,0.0]]])
        self.assertEqual(float(model(image,depth,[robot]).sum()), 0.0)
        depth[0,1,1] = 2.0
        volume = model(image,depth,[robot])
        self.assertTrue(torch.isfinite(volume).all())
        self.assertEqual(float(volume.sum()), 1.0)

    def test_rmse_recall_and_failure_denominator(self):
        self.assertAlmostEqual(distribution([3,4])["rmse"], math.sqrt(12.5))
        hits = same_cell_hits([[16,0],[-16,0]], [0,0], [32,32], [1,2])
        self.assertTrue(hits["1"])
        self.assertFalse(same_cell_hits([[-16,0]], [0,0], [32,32], [1])["1"])
        rows = [{"timestamp_s": i/5, "gps_reset": i==0, "fine_error_m": e,
                 "registration_added": e is not None, "recall_cell": {str(k):i==0 for k in (1,3,5,10)}} for i,e in enumerate([3.0,None])]
        summary = summarize(rows)
        self.assertEqual(summary["fine_valid_fraction"], 0.5)
        self.assertEqual(summary["fine_success_all_attempts"]["3"], 0.5)

    def test_rpe_interval_independent_of_output_rate(self):
        for hz in (5,10):
            rows = [{"timestamp_s": i/hz, "gps_pose_en_yaw": [i/hz,0,np.pi/2],
                     "bevloc_pose_en_yaw": [1.1*i/hz+3,4,np.pi/2]} for i in range(hz*3+1)]
            m = trajectory_metrics(rows,"bevloc_pose_en_yaw")
            self.assertAlmostEqual(m["rpe_translation_m"]["rmse"], 0.1)
            self.assertAlmostEqual(m["rpe_pair_interval_s"]["mean"], 1.0)

    def test_trajectory_artifact_absolute_path(self):
        from aeromatch.eval.eval_utils import TrajectorySaver
        import rosbag
        with tempfile.TemporaryDirectory() as directory:
            saver = TrajectorySaver()
            saver.save_pose(0, "GPS", 1000.0, np.array([1,2,0]))
            saver.write_bag(str(Path(directory)/"evaluation"))
            with rosbag.Bag(str(Path(directory)/"evaluation.bag")) as bag:
                self.assertEqual(bag.get_message_count(), 1)

    def _evaluation_step_wiring(self, availability):
        import aeromatch.models.bev_loc as module
        from aeromatch.eval.eval_utils import MetricCalculator
        from aeromatch.utils.cv import quaternion_to_yaw
        settings = {"training":{"map_padding":16},"sensor":{"K":np.eye(3).tolist()},
                    "grid_size":[32,32,16],"coarse_crop_size":[384,384],
                    "eval":{"mode":"closed_loop","gps_prior_period_s":10,"yaw_source":"gps_resets_then_vo"}}
        class Aerial:
            prior_loc = None
            prior_yaw = 0.0
            crop_available = True
            def search_crop_status(self):
                return {"available": self.crop_available, "bounds_xyxy": [0, 0, 384, 384] if self.crop_available else [-1, 0, 383, 384]}
            coord_tform = SimpleNamespace(resolution=[0.3,-0.3])
            aero_net_fine = None
            def gps_to_east_north(self, odom):
                return np.array([float(odom[1])]), np.array([float(odom[0])])
            def set_prior_loc_gps(self, odom):
                self.prior_loc = np.array([float(odom[1]),float(odom[0])])
            def set_prior_loc_east_north(self, en):
                self.prior_loc = np.asarray(en).reshape(2)
            def set_prior_yaw(self, value):
                self.prior_yaw = float(value) if np.isscalar(value) else quaternion_to_yaw(value[3:7])
            def extract_chip_from_en(self, *args, **kwargs):
                return np.zeros((384,384,3),dtype=np.uint8)
        target = np.tile([192,192],(8,1))
        matches = np.array([[192+32*i,192] for i in range(10)])
        prob = np.zeros((384,384))
        prob[190:195,190:195] = 1/25
        matcher = SimpleNamespace(match_coarse=lambda *a: (matches,np.zeros((384,384))),
                                  match_fine=lambda *a: (np.zeros((384,384)),np.zeros((384,384)),np.array([192,192]),prob))
        forward_calls = []
        def forward(*args):
            forward_calls.append(True)
            return (None,None,None,None,None,target)
        model = SimpleNamespace(settings=settings,device="cpu",eval_type="closed_loop",aero_bev=Aerial(),
                                metric_calc=MetricCalculator([1,3,5,10],[384,384],[32,32]),k=0,
                                cam_calib={"K":np.eye(3)},odom_wrapper=None,vo_factor_graph=None,bevloc_factor_graph=None,
                                traj_num=0,matcher=matcher,logger=None,log=lambda *a,**kw:None,
                                forward=forward)
        with tempfile.TemporaryDirectory() as directory:
            model.evaluation_recorder=MetricsRecorder(Path(directory)/"frames.jsonl",settings["eval"])
            with patch.object(module,"visualize_coarse_result",return_value=np.zeros((8,8,3),dtype=np.uint8)), patch.object(module,"visualize_fine_result",return_value=np.zeros((8,8,3),dtype=np.uint8)), patch.object(module,"overlay_localization",side_effect=lambda image,*a:image):
                for n, end in enumerate((7,9,11)):
                    odom=torch.zeros((8,13),dtype=torch.float64)
                    odom[:,0]=torch.arange(end-7,end+1)
                    odom[:,6]=1
                    batch={"traj_num":torch.zeros(8,dtype=torch.long),"gps_odom":odom,"local_odom":odom[:,:7],
                           "color_img":torch.ones((8,3,2,3)),"aerial_img":torch.ones((8,2,32,32,3)),
                           "img_scale":torch.ones((8,2)),"depth_img":torch.ones((8,2,3)),"imu":torch.zeros((8,40,6)),
                           "imu_ts":torch.zeros((8,40)),"image_timestamp":1000+torch.arange(end-7,end+1,dtype=torch.float64)/10,
                           "source_index":torch.arange(end-7,end+1)}
                    model.aero_bev.crop_available = availability[n]
                    module.BEVLoc.test_step(model,batch,n)
            rows=model.evaluation_recorder.rows
            self.assertEqual([r["gps_reset"] for r in rows],[True,False,False])
            self.assertEqual([r["gps_heading_supplied"] for r in rows],[True,False,False])
            self.assertEqual(len(rows),3)
            self.assertEqual(len(forward_calls),sum(availability))
            self.assertEqual(model.vo_factor_graph.counter,3)
            self.assertEqual(model.bevloc_factor_graph.counter,3)
            self.assertEqual(model.metric_calc.frames,3)
            self.assertEqual([r["source_frame_index"] for r in rows],[7,9,11])
            for row,available in zip(rows,availability):
                self.assertEqual(row["map_crop_available"],available)
                self.assertIsNotNone(row["tartanvo_pose_en_yaw"])
                self.assertIsNotNone(row["bevloc_pose_en_yaw"])
                if not available:
                    self.assertEqual(row["matching_failure"],"search_crop_outside_map")
                    self.assertIsNone(row["fine_error_m"])
                    self.assertFalse(row["registration_added"])
                    self.assertFalse(any(row["recall_cell"].values()))
            summary=model.evaluation_recorder.summary()
            self.assertEqual(summary["fine_failures"],3-sum(availability))
            self.assertAlmostEqual(summary["fine_valid_fraction"],sum(availability)/3)
            self.assertAlmostEqual(summary["recall_cell"]["1"],sum(availability)/3)
            self.assertEqual(summary["matching_failure_counts"].get("search_crop_outside_map",0),3-sum(availability))
            model.evaluation_recorder.close()

    def test_evaluation_step_wiring_without_neural_inference(self):
        self._evaluation_step_wiring([True,True,True])

    def test_map_failure_keeps_odometry_denominators_and_recovers(self):
        self._evaluation_step_wiring([True,False,True])

    def test_all_map_failures_still_record_every_window(self):
        self._evaluation_step_wiring([False,False,False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
