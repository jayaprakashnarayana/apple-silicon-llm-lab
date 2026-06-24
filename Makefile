.PHONY: all preflight quantize serve smoke-test benchmark evaluate clean

all: preflight quantize
	@echo "Ready to serve! Run 'make serve' in one terminal, then 'make smoke-test' in another."

preflight:
	./scripts/00_preflight.py

quantize:
	./scripts/01_quantize.sh

quantize-fast:
	./scripts/01_quantize.sh --fast

serve:
	./scripts/02_serve.sh

smoke-test:
	./scripts/03_smoke_test.py

benchmark:
	./scripts/04_benchmark.sh

evaluate:
	./scripts/05_evaluate.sh

clean:
	rm -rf benchmarks/* eval/* models/*
