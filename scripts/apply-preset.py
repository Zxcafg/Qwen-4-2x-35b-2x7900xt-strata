"""Apply a DF2 preset JSON onto an existing Strata profile JSON."""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, help="Base Strata profile JSON")
parser.add_argument("preset", type=Path, help="Preset JSON (e.g. config/df2-wide32.preset.json)")
parser.add_argument("binary", type=Path, help="Path to built strata binary")
parser.add_argument("output", type=Path, help="Output profile JSON (created with mode 0600)")
opts = parser.parse_args()

profile = json.loads(opts.source.read_text())
preset = json.loads(opts.preset.read_text())
args = list(profile["args"])

if "--ssd-experts" not in args or "--ple-io" not in args or args[args.index("--ple-io") + 1] != "mmap":
    parser.error("Expected --ssd-experts and --ple-io mmap in source profile")
if not opts.binary.is_file() or not os.access(opts.binary, os.X_OK):
    parser.error("Expected an executable strata binary")

for k, v in preset["options"].items():
    if args.count(k) > 1:
        parser.error(f"Duplicate option {k}")
    if k in args:
        args[args.index(k) + 1] = str(v)
    else:
        args.extend([k, str(v)])

profile["args"] = args
profile["exe"] = str(opts.binary.resolve())
profile.setdefault("env", {})
profile["env"].pop("STRATA_DF2_BY_LOAD", None)
profile["env"].update(preset["env"])
if "user_args" in preset:
    profile["user_args"] = list(preset["user_args"])

with os.fdopen(os.open(opts.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
    json.dump(profile, out, ensure_ascii=False, indent=2)
    out.write("\n")
print(f"Wrote {opts.output}")
