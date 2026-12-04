IMAGE=yubi-mm

.PHONY: build run test bench ui

build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

test:
	docker run --rm $(IMAGE) pytest -q --cov=src

bench:
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m mm.cli bench --profile full

ui:
	docker run --rm -p 8000:8000 $(IMAGE) python -m mm.cli serve
