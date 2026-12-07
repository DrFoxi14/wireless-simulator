.PHONY: install test demo near-far receivers detectors users

install:
	python -m pip install -e ".[plots,test]"

test:
	python -m pytest -q

demo:
	wireless-sim simulate --config configs/hall_100.json --out results/hall_100 --plot

near-far:
	wireless-sim sweep-near-far --config configs/hall_100.json --spans-db 0,10,20,30,40 --seeds 5

receivers:
	wireless-sim sweep-receivers --config configs/hall_100.json --receiver-counts 1,2,4,8 --seeds 5

detectors:
	wireless-sim compare-detectors --config configs/hall_100.json --detectors matched_filter,decorrelator,mmse --seeds 5

users:
	wireless-sim sweep-users --config configs/hall_100.json --user-counts 8,16,32,64,100 --seeds 5
