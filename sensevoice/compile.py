#!/usr/bin/env python3
"""Probe, prepare or compile SenseVoice ONNX on Ascend310B1."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import onnx
from google.protobuf.message import DecodeError
from adapt import input_shape, prepare, profile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ('probe', 'check', 'plan', 'prepare', 'compile'):
        modes.add_argument('--' + mode, action='store_true')
    parser.add_argument('model', type=Path)
    parser.add_argument('--frames', type=int, default=None)
    parser.add_argument('--output', type=Path, help='OM prefix (without .om)')
    parser.add_argument('--work-dir', type=Path, help='New directory for prepared graph and reports')
    parser.add_argument('--expect-matmuls', type=int)
    parser.add_argument('--profile-output', type=Path, help='Write JSON profile during probe/check/plan')
    args = parser.parse_args()
    if args.frames is not None and args.frames <= 0:
        parser.error('--frames must be positive')
    try:
        model = onnx.load(str(args.model), load_external_data=False)
        report = profile(model)
        if args.profile_output:
            with args.profile_output.open('x') as out:
                json.dump(report, out, ensure_ascii=False, indent=2)
        if args.probe:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.frames is None:
            features = [v for v in model.graph.input if v.name in ('x', 'speech')]
            dims = features[0].type.tensor_type.shape.dim if features else []
            args.frames = dims[1].dim_value if len(dims) == 3 and dims[1].HasField('dim_value') and dims[1].dim_value > 0 else 256
        shape, _ = input_shape(model, args.frames)
        print(f'Input shape: {shape}', flush=True)
        print(f'Quantized graph: {report["quantized"]}; target: Ascend310B1; format: ND', flush=True)
        if args.check:
            onnx.checker.check_model(str(args.model))
            print('ONNX structure checked; adapter eligibility is checked during --prepare.')
            return 0
        output = args.output or args.model.with_name(f'{args.model.stem}_frames{args.frames}')
        work = args.work_dir or Path(str(output) + '.sensevoice')
        if args.plan:
            print(f'Preparation directory: {work}')
            command = [sys.executable, str(Path(__file__).resolve()), '--compile', str(args.model),
                       '--frames', str(args.frames), '--output', str(output), '--work-dir', str(work)]
            if args.expect_matmuls is not None:
                command += ['--expect-matmuls', str(args.expect_matmuls)]
            print('Command: ' + shlex.join(command))
            print('ATC_INPUT_FORMAT=ND; ATC_PRECISION_MODE=allow_fp32_to_fp16; original then configured retries')
            return 0
        del model
        prepared, shape, changes = prepare(args.model, work, args.frames, args.expect_matmuls)
        print(json.dumps(changes, indent=2), flush=True)
        if args.prepare:
            return 0
        env = {**os.environ, 'ONNX_PYTHON': sys.executable, 'ATC_INPUT_FORMAT': 'ND',
               'SOC_VERSION': 'Ascend310B1', 'ATC_PRECISION_MODE': 'allow_fp32_to_fp16'}
        env.setdefault('OMP_NUM_THREADS', '2')
        env.setdefault('TE_PARALLEL_COMPILER', '2')
        if changes.get('adapter') == 'historical_reference':
            env.setdefault('AUTO_FALLBACK', '0')
            env.setdefault('ATC_LOG_LEVEL', 'error')
            env.setdefault('ASCEND_GLOBAL_LOG_LEVEL', '3')
            headers = ['/usr/include/c++/11', '/usr/include/aarch64-linux-gnu/c++/11',
                       '/usr/include/c++/11/backward']
            if all(Path(path).is_dir() for path in headers):
                env.setdefault('CPLUS_INCLUDE_PATH', ':'.join(headers))
                env.setdefault('CPATH', env['CPLUS_INCLUDE_PATH'])
        return subprocess.call(['bash', str(ROOT / 'onnx_to_om.sh'), str(prepared), str(output), shape], env=env)
    except (ValueError, OSError, DecodeError, onnx.checker.ValidationError) as exc:
        print(f'SenseVoice workflow stopped: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
