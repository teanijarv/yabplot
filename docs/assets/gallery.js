// the gallery popup (docs/gallery.md): a picture large, with the code that drew it under it.
// the code of each picture waits in a hidden block (#code-<id>) and moves into the popup while it is open.
document$.subscribe(function () {
  var links = Array.prototype.slice.call(document.querySelectorAll('.yab-tiles a[data-pid]'));
  if (!links.length) return;

  var dialog = document.createElement('dialog');
  dialog.className = 'yab-pop';
  dialog.innerHTML =
    '<div class="yab-pop__inner">' +
    '<div class="yab-pop__bar">' +
    '<span class="yab-pop__note" aria-live="polite"></span>' +
    '<button type="button" data-step="-1" aria-label="previous picture" title="previous (←)">&#8249;</button>' +
    '<button type="button" data-step="1" aria-label="next picture" title="next (→)">&#8250;</button>' +
    '<button type="button" data-close aria-label="close" title="close (esc)" autofocus>&#215;</button>' +
    '</div>' +
    '<img alt=""><p class="yab-pop__caption"></p><div class="yab-pop__code"></div>' +
    '</div>';
  links[0].closest('.md-typeset').appendChild(dialog);  // inside the article, so the code keeps the page's look

  var img = dialog.querySelector('img');
  var caption = dialog.querySelector('.yab-pop__caption');
  var slot = dialog.querySelector('.yab-pop__code');
  var note = dialog.querySelector('.yab-pop__note');
  var current = 0;
  var code = null;
  var home = null;

  function putBack() {
    if (code) home.appendChild(code);
    code = null;
  }

  function show(i) {
    putBack();
    current = (i + links.length) % links.length;
    var link = links[current];
    img.src = link.getAttribute('href');
    img.style.width = link.dataset.w + 'px';  // the size page.py worked out: no picture is blown up past its pixels
    img.style.aspectRatio = link.dataset.w + ' / ' + link.dataset.h;
    img.alt = link.querySelector('img').alt;
    caption.textContent = link.parentNode.querySelector('figcaption').textContent;
    code = document.getElementById('code-' + link.dataset.pid);
    if (code) {
      home = code.parentNode;
      slot.appendChild(code);
    }
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
  }

  // material copies through a text box at the end of the page, which an open popup keeps out of reach:
  // copy through one inside the popup instead, and say so there (material's own notice sits behind it)
  function copy(text) {
    var area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.className = 'yab-pop__copy';
    dialog.appendChild(area);
    area.select();
    var done = document.execCommand('copy');
    area.remove();
    note.textContent = done ? 'copied' : 'select the code to copy it';
    setTimeout(function () { note.textContent = ''; }, 1600);
  }

  links.forEach(function (link, i) {
    link.addEventListener('click', function (event) {
      event.preventDefault();
      show(i);
    });
  });

  dialog.addEventListener('click', function (event) {
    var button = event.target.closest('button');
    if (button && button.hasAttribute('data-clipboard-target')) {
      event.stopPropagation();  // keep material's copy from running too
      copy(slot.querySelector('pre code').textContent);
    } else if (event.target === dialog || (button && button.hasAttribute('data-close'))) {
      dialog.close();  // a click on the dark backdrop, or on the cross
    } else if (button && button.dataset.step) {
      show(current + Number(button.dataset.step));
    }
  });

  dialog.addEventListener('keydown', function (event) {
    if (event.key === 'ArrowLeft') show(current - 1);
    if (event.key === 'ArrowRight') show(current + 1);
  });

  dialog.addEventListener('close', putBack);
});
