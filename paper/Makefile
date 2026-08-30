all: main.pdf

main.pdf: main.tex references.bib figures/fig_architecture.pdf figures/fig_tasks.pdf figures/fig_training.pdf
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.blg *.log *.out *.toc main.pdf
