// the resources page: a click on a small picture of an atlas version opens it large, with its
// numbers; the arrows step through the other versions of that atlas
document$.subscribe(function () {
  var pics = document.querySelectorAll('.md-typeset img.yab-zoom');
  if (!pics.length) return;

  var dialog = document.createElement('dialog');
  dialog.className = 'yab-pop yab-pop--pic';
  dialog.innerHTML =
    '<div class="yab-pop__inner">' +
    '<div class="yab-pop__bar">' +
    '<span class="yab-pop__note"></span>' +
    '<button type="button" data-step="-1" aria-label="previous" title="previous (←)">&#8249;</button>' +
    '<button type="button" data-step="1" aria-label="next" title="next (→)">&#8250;</button>' +
    '<button type="button" data-close aria-label="close" title="close (esc)" autofocus>&#215;</button>' +
    '</div><img alt=""></div>';
  pics[0].closest('.md-typeset').appendChild(dialog);
  var big = dialog.querySelector('img');
  var note = dialog.querySelector('.yab-pop__note');
  var row = [], current = 0;

  // the large picture sits in the folder above the small one (data-big="../name.webp")
  function bigSrc(im) {
    return im.dataset.big ? new URL(im.dataset.big, im.currentSrc || im.src).href : (im.currentSrc || im.src);
  }

  function show(i) {
    current = (i + row.length) % row.length;
    var im = row[current];
    var caption = im.closest('figure').querySelector('figcaption');
    big.src = bigSrc(im);
    big.alt = im.alt;
    note.innerHTML = caption ? caption.innerHTML : '';
    if (!dialog.open) dialog.showModal();
  }

  pics.forEach(function (im) {
    im.addEventListener('pointerenter', function () { new Image().src = bigSrc(im); });
    im.addEventListener('click', function () {
      row = Array.prototype.slice.call(im.closest('.yab-variants').querySelectorAll('img.yab-zoom'));
      show(row.indexOf(im));
    });
  });

  dialog.addEventListener('click', function (event) {
    var step = event.target.closest('[data-step]');
    if (step) show(current + Number(step.dataset.step));
    else if (event.target.closest('[data-close]') || event.target === dialog) dialog.close();
  });

  dialog.addEventListener('keydown', function (event) {
    if (event.key === 'ArrowLeft') show(current - 1);
    if (event.key === 'ArrowRight') show(current + 1);
  });
});
