import argparse

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--phase", choices=["dev", "full"], default="full")
args, rest = parser.parse_known_args()

from offline_guard import isolate_network

isolate_network()

import sys

if args.phase == "dev" and "--lexical-only" in rest:
    print("Offline lexical retrieval: socket syscalls blocked.", flush=True)
else:
    import onnxruntime as ort
    ort.disable_telemetry_events()
    print("Offline inference: socket syscalls blocked; ONNX telemetry disabled.", flush=True)

if args.phase == "dev":
    from evaluate import main
else:
    from evaluate_full import main

sys.argv = [sys.argv[0], *rest]
main()
