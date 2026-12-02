#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
python_bin="$1"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
cp "$root"/tests/sdk/{pytest.ini,installed_smoke.py} "$scratch/"
cp "$root"/apps/mom-native-cells/{test_public_sdk.py,test_model_assets.py,test_model_registry.py} "$scratch/"
cd "$scratch"
unset PYTHONPATH
"$python_bin" -m pytest -c pytest.ini -q test_public_sdk.py test_model_assets.py test_model_registry.py installed_smoke.py
