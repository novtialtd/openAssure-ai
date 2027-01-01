set -e
mkdir -p data out
python -W ignore tools/measure_say_it.py --data data --half first --tests 123 --part $1/8 --out out/first-$1.csv
