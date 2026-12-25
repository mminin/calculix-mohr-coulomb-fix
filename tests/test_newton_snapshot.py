"""Native capture checks: selection, byte preservation, and explicit stop status."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'))
from newton_snapshot import instrument


class SnapshotTests(unittest.TestCase):
    def test_unknown_driver_is_rejected(self):
        with self.assertRaises(ValueError):
            instrument('not the supported load-control solver')

    def test_native_capture_is_read_only_and_stops_explicitly(self):
        include = Path(__file__).resolve().parents[1]/'verify'
        source = r'''
#include <stdio.h>
#include <stdlib.h>
typedef int ITG;
#include "newton_snapshot.h"
int main(int argc,char **argv){
  double values[100],saved[100],correction[1]={-2.5};
  int integers[100]={0};char labels[8]="C3D20 E";
  for(int i=0;i<100;i++)values[i]=saved[i]=i+0.125;
  MDDim d={2,34,atoi(argv[1]),0,1,1,1,4,1,7,1,4,2,1,
           1,1,0,0,0,1,1,1.,.5,.01};
  md_before(&d,values,values,integers,integers,values,values,
    integers,integers,labels,integers,integers,values,integers,
    values,integers,values,values,values,values,values,values);
  md_after(correction);
  return memcmp(values,saved,sizeof(values))?9:0;
}
'''
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'probe.c').write_text(source)
            subprocess.run(['cc', '-std=c99', '-Wall', '-Werror', '-I', str(include),
                            '-DMD_STEP=2', '-DMD_INCREMENT=34', '-DMD_ATTEMPT=1',
                            '-DMD_FIRST=3', '-DMD_LAST=5', str(root/'probe.c'),
                            '-o', str(root/'probe')], check=True, capture_output=True)
            env = {k:v for k,v in os.environ.items() if k != 'CCX_DIAG_DIR'}
            def run(iteration):
                return subprocess.run([str(root/'probe'), str(iteration)], env=env,
                                      capture_output=True).returncode
            self.assertEqual(run(5), 0)  # disabled, no forced stop
            env['CCX_DIAG_DIR'] = str(root)
            self.assertEqual(run(2), 0)  # outside selected range
            self.assertFalse((root/'s2-i34-a1-n2').exists())
            self.assertEqual(run(3), 0)  # capture and continue
            capture = root/'s2-i34-a1-n3'
            self.assertEqual((capture/'ad.bin').read_bytes(), struct.pack('d', .125))
            self.assertEqual((capture/'rhs.bin').read_bytes(), struct.pack('d', .125))
            self.assertEqual((capture/'correction.bin').read_bytes(), struct.pack('d', -2.5))
            self.assertEqual(json.loads((capture/'meta.json').read_text())['iteration'], 3)
            self.assertEqual(run(3), 201)  # refuse to mix a rerun with stale arrays
            self.assertEqual((capture/'correction.bin').read_bytes(), struct.pack('d', -2.5))
            self.assertEqual(run(5), 86)  # complete final capture, not acceptance
            final = root/'s2-i34-a1-n5'
            self.assertEqual((final/'correction.bin').read_bytes(), struct.pack('d', -2.5))
            # Optional continuation must preserve the original program flow.
            subprocess.run(['cc', '-std=c99', '-I', str(include), '-DMD_STOP=0',
                            '-DMD_STEP=2', '-DMD_INCREMENT=34', '-DMD_ATTEMPT=1',
                            '-DMD_FIRST=3', '-DMD_LAST=5', str(root/'probe.c'),
                            '-o', str(root/'continue')], check=True, capture_output=True)
            continued = root/'continued'; continued.mkdir()
            env['CCX_DIAG_DIR'] = str(continued)
            result = subprocess.run([str(root/'continue'), '5'], env=env, capture_output=True)
            self.assertEqual(result.returncode, 0)
            self.assertEqual((continued/'s2-i34-a1-n5/correction.bin').read_bytes(), struct.pack('d', -2.5))


if __name__ == '__main__':
    unittest.main()
