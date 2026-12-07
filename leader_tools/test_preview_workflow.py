"""Exercise reference capture through the preview loop without serial hardware."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import preview_leader as preview


class PreviewWorkflowTests(unittest.TestCase):
    def run_preview(self, *, reset=True, moving=False, frames=190, press_r=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mapping = root / 'mapping.json'
            original = dict(side='left', reference_file='old.json', counts_per_turn=4096,
                            reference_joint_deg=[90,90,90,0,0,0,0],
                            signs=[1,1,-1,1,-1,-1,1])
            mapping.write_text(json.dumps(original))
            (root / 'old.json').write_text(json.dumps(dict(side='left', reference_counts=[0]*7)))
            reader = MagicMock()
            sample_count = 0

            def sample():
                nonlocal sample_count
                sample_count += 1
                value = 500 + (sample_count * 3 if moving else 0)
                return dict(monotonic_s=sample_count * .05,
                            motors=[dict(id=i, position=value) for i in range(1,8)])

            reader.sample.side_effect = sample
            reader.inventory.return_value = []
            viewer = MagicMock()
            viewer.is_running.side_effect = [True]*frames + [False]
            data = MagicMock()
            data.qpos = np.zeros(7)

            def launch(*args, **kwargs):
                if press_r:
                    kwargs['key_callback'](82)
                return viewer

            args = ['--live', '--mapping', str(mapping), '--log', str(root/'raw.jsonl')]
            if reset:
                args.append('--reset')
            output = io.StringIO()
            with patch.object(preview, 'Reader', return_value=reader), \
                 patch.object(preview, 'make_model', return_value=(MagicMock(), data, list(range(7)), np.zeros(3))), \
                 patch('mujoco.viewer.launch_passive', side_effect=launch), \
                 patch('mujoco.mj_forward'), patch.object(preview.time, 'sleep'), \
                 contextlib.redirect_stdout(output):
                self.assertEqual(preview.main(args), 0)
            reader.close.assert_called_once()
            viewer.close.assert_called_once()
            updated = json.loads(mapping.read_text())
            rows = [json.loads(line) for line in (root/'raw.jsonl').read_text().splitlines()]
            if (reset or press_r) and not moving and frames >= 162:
                self.assertNotEqual(updated['reference_file'], 'old.json')
                self.assertEqual(updated['signs'], original['signs'])
                self.assertEqual(updated['reference_joint_deg'], original['reference_joint_deg'])
                np.testing.assert_allclose(np.degrees(data.qpos), original['reference_joint_deg'])
                self.assertEqual(len(list(root.glob('mapping.backup_*.json'))), 1)
                self.assertEqual(sum(row['kind']=='reference_reset' for row in rows), 1)
            else:
                self.assertEqual(updated, original)
                self.assertEqual(list(root.glob('mapping.backup_*.json')), [])
            self.assertEqual(sum(row['kind']=='sample' for row in rows), frames)
            return output.getvalue()

    def test_startup_reset_updates_preview_and_shared_reference(self):
        self.run_preview()

    def test_r_key_resets_without_reopening_serial(self):
        self.run_preview(reset=False, press_r=True)

    def test_moving_capture_retains_previous_reference(self):
        self.assertIn('Reference unchanged', self.run_preview(moving=True))

    def test_closing_viewer_cancels_pending_reset(self):
        self.run_preview(frames=50)

    def test_preview_shows_only_the_selected_arm(self):
        for side in preview.SIDES:
            with self.subTest(side=side):
                config, _ = preview.load_mapping(preview.HERE/f'examples/{side}_mapping_draft.json', side)
                model, _, addresses, _ = preview.make_model(None, config)
                shown = {model.body(model.geom_bodyid[i]).name
                         for i in range(model.ngeom) if model.geom_group[i] == 0}
                for other in preview.SIDES:
                    self.assertEqual(preview.WRIST_LINKS[other] in shown, other == side)
                joint_bodies = {model.body(model.joint(n).bodyid[0]).name for n in preview.ROBOT_JOINTS[side]}
                self.assertLessEqual(joint_bodies, shown)

    def test_read_mode_forwards_capture_options_without_model_or_serial_initialization(self):
        with patch('read_leader.main', return_value=0) as read, patch.object(preview, 'make_model') as model:
            self.assertEqual(preview.main(['--read', '--seconds', '5', '--capture', 'pose.json']), 0)
            read.assert_called_once_with(['--seconds', '5', '--capture', 'pose.json'])
            model.assert_not_called()


if __name__ == '__main__':
    unittest.main()
