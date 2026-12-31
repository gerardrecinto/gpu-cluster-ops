import itertools
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from gpucap.plan import BYTES, GPUS_GIB, MODELS, gpus_needed

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_browser_planner_matches_python():
    cases = list(itertools.product(MODELS, BYTES, (512, 8192, 131072), (1, 8, 64), GPUS_GIB))
    script = ("const p=require('./docs/planner.js');"
              "console.log(JSON.stringify(JSON.parse(process.argv[1]).map(c=>{const r=p.plan(...c);return [r.gpus,r.need]})))")
    out = subprocess.run(["node", "-e", script, json.dumps(cases)], cwd=ROOT, capture_output=True, text=True, check=True)
    for (model, dtype, context, seqs, gpu), (n, need) in zip(cases, json.loads(out.stdout)):
        py_n, py_need = gpus_needed(MODELS[model], dtype, context, seqs, gpu)
        assert (n, round(need, 1)) == (py_n, py_need), (model, dtype, context, seqs, gpu)
