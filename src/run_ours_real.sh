#!/bin/bash
# List of possible mode values
methods=(
  "real_godox_eosRP"
  "real_godox_sony"
  "real_godox_iphone15promax"
  "real_godox_dji_pocket3"

)
# Iterate over each method and execute the Python script
for method in "${methods[@]}"; do
  echo "Running with mode: $method"
  python3 src/estimate.py -m "$method"
done
