'use strict';

const button = document.getElementById('test-challenge');
const embed = document.querySelector('script[data-sandbox="true"]');
let resetLabel;

function unavailable() {
  clearTimeout(resetLabel);
  button.textContent = 'Challenge unavailable. Try again';
  resetLabel = setTimeout(() => { button.textContent = 'Test challenge'; }, 3000);
}

window.addEventListener('click', event => {
  if (event.target !== button) return;
  clearTimeout(resetLabel);
  button.textContent = 'Test challenge';
  // An older publisher SDK may ignore data-sandbox. Keep these visits out of the live queue.
  if (embed?.dataset.sandboxReady !== 'true') {
    event.preventDefault();
    event.stopPropagation();
    unavailable();
  }
}, true);
button.addEventListener('cutroom:continue', event => {
  if (event.detail.status === 'unavailable' || event.detail.status === 'empty') unavailable();
});
