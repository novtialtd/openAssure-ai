set -e
mkdir -p data out
python -W ignore tools/measure_say_it.py --data data --half second --cases 120 --tests 123456 --part $1/8 --out out/second-$1.csv
python -m pip install -q '.[captum]'
python -W ignore tools/measure_say_it.py --data data --half second --cases 120 --tests 45 --part $1/8 --out out/second-captum-$1.csv
