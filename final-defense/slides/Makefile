.PHONY: all preview clean

all: slides.pdf

slides.pdf: build.py assets/mas-08-3.json $(wildcard assets/*.png) ../../project-proposal/slides/assets/hse-logo.png
	uv run --script build.py

preview: slides.pdf
	mkdir -p build/preview
	pdftoppm -png -scale-to 1440 slides.pdf build/preview/slide

clean:
	rm -f slides.pdf build/preview/slide-*.png
