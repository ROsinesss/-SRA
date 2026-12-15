import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.places365_official_sit.check_geometry_pilot_offline import runtime_environment


class OfflineEnvironmentTests(unittest.TestCase):
    def test_project_hook_loaded_in_real_child_process(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'sitecustomize.py').write_text('import os\nos.environ["PILOT_TEST_HOOK"]="loaded"\n')
            env = runtime_environment(root)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(env['HF_HUB_OFFLINE'], '1')
            self.assertEqual(env['PYTHONPATH'].split(os.pathsep)[0], str(root))
            result = subprocess.run([sys.executable, '-c',
                'import os; assert os.environ.get("PILOT_TEST_HOOK")=="loaded"'],
                cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
