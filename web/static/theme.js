// the button for the dark mode, on every page. the page sets the theme itself before it is drawn

const button = document.getElementById('theme')
const now = () => document.documentElement.dataset.theme
const show = () => { button.textContent = now() === 'dark' ? 'light mode' : 'dark mode' }
button.onclick = () => {
  document.documentElement.dataset.theme = now() === 'dark' ? 'light' : 'dark'
  localStorage.setItem('theme', now())
  show()
}
show()
