// the buttons that copy the citation of yabplot, on every page that has them

const COPY = {
  citation: 'Anijärv, T. E. (2026). yabplot: yet another brain plot for unified neuroimaging visualization in Python. '
    + 'Journal of Open Source Software, 11(128), 11157. https://doi.org/10.21105/joss.11157',
  bibtex: `@article{Anijarv2026yabplot,
  author  = {Anijärv, Toomas Erik},
  title   = {yabplot: yet another brain plot for unified neuroimaging visualization in Python},
  journal = {Journal of Open Source Software},
  year    = {2026},
  volume  = {11},
  number  = {128},
  pages   = {11157},
  doi     = {10.21105/joss.11157},
  url     = {https://doi.org/10.21105/joss.11157}
}
`}

for (const button of document.querySelectorAll('[data-copy]')) {
  const text = button.textContent
  button.onclick = async () => {
    await navigator.clipboard.writeText(COPY[button.dataset.copy])
    button.textContent = 'copied'
    setTimeout(() => { button.textContent = text }, 1500)
  }
}
