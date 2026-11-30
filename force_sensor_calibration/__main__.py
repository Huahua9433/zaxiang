"""Run with python3 -m force_sensor_calibration <command> --help."""
import argparse
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["collect", "prepare", "fit", "replay", "verify", "activate", "acceptance", "inspect"])
    args = p.parse_args(sys.argv[1:2])
    rest = sys.argv[2:]
    if args.command == "activate":
        a = argparse.ArgumentParser(description="Activate a separately verified calibration; no hardware access")
        a.add_argument("--calibration", required=True)
        a.add_argument("--validation", required=True)
        values = a.parse_args(rest)
        from .verify import activate
        activate(values.calibration, values.validation)
        return 0
    import importlib
    module = "inspect_raw" if args.command == "inspect" else args.command
    return importlib.import_module(f".{module}", __package__).main(rest)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise SystemExit(f"ERROR: {exc}")
