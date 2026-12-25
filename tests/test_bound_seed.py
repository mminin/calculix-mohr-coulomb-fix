"""A captured-state seed cannot overwrite a correction before validation."""
import ctypes
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class BoundSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(); cls.root = Path(cls.temp.name)
        source = cls.root/'probe.c'
        source.write_text('#include "bound_seed.h"\n'
            'int same(const char*a,const char*b){return bound_seed_equal(a,b);}\n'
            'int read_seed(const char*p,size_t n,double*b){return bound_seed_read(p,n,b);}\n'
            'int enabled(void){return bound_seed_enabled("CCX_TEST_BOUND_SEED");}\n')
        subprocess.run(['cc','-std=c99','-Wall','-Werror','-shared','-fPIC',
            '-I',str(ROOT/'verify/issue020'),str(source),'-o',str(cls.root/'probe.so')],
            check=True,capture_output=True)
        cls.lib = ctypes.CDLL(str(cls.root/'probe.so'))
        cls.lib.same.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        cls.lib.read_seed.argtypes = [ctypes.c_char_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_double)]

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_binding_rejects_missing_truncated_extended_and_changed_capture(self):
        a,b = self.root/'reference',self.root/'fresh'
        a.write_bytes(b'x'*8192+b'end')
        for payload, expected in ((a.read_bytes(),1),(b'x'*8192,0),
                                  (a.read_bytes()+b'x',0),(b'y'+a.read_bytes()[1:],0)):
            b.write_bytes(payload)
            with self.subTest(expected=expected,payload_size=len(payload)):
                self.assertEqual(self.lib.same(os.fsencode(a),os.fsencode(b)),expected)
        self.assertEqual(self.lib.same(os.fsencode(a),os.fsencode(self.root/'missing')),0)

    def test_bad_seed_leaves_live_correction_untouched(self):
        p=self.root/'seed.bin'
        for values in ((1.,2.),(1.,),(1.,2.,3.),(1.,float('nan')),(float('inf'),2.)):
            p.write_bytes(struct.pack('='+len(values)*'d',*values))
            live=(ctypes.c_double*2)(17.,19.)
            expected=int(values==(1.,2.))
            with self.subTest(values=values):
                self.assertEqual(self.lib.read_seed(os.fsencode(p),2,live),expected)
                self.assertEqual(list(live),[1.,2.] if expected else [17.,19.])
        p.write_bytes(struct.pack('=2d',1.,2.)+b'\x00')
        live=(ctypes.c_double*2)(17.,19.)
        self.assertEqual(self.lib.read_seed(os.fsencode(p),2,live),0)
        self.assertEqual(list(live),[17.,19.])
        for count in (0, ctypes.c_size_t(-1).value):
            self.assertEqual(self.lib.read_seed(os.fsencode(p),count,live),0)
            self.assertEqual(list(live),[17.,19.])

    def test_opt_in_requires_exact_one(self):
        for value in ('0','','yes','11','1'):
            with self.subTest(value=value),patch.dict(os.environ,CCX_TEST_BOUND_SEED=value):
                self.assertEqual(self.lib.enabled(),int(value=='1'))


if __name__ == '__main__': unittest.main()
