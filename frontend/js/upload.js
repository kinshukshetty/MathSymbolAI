/* upload.js — drag-and-drop / browse image upload with client-side validation. */

window.MathSymbolUpload = (function () {
  'use strict';

  const MAX_BYTES = 8 * 1024 * 1024;
  const ALLOWED_TYPES = ['image/png', 'image/jpeg'];
  const ALLOWED_EXTENSIONS = ['png', 'jpg', 'jpeg'];

  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const browseButton = document.getElementById('browseButton');
  const preview = document.getElementById('uploadPreview');
  const message = document.getElementById('uploadMessage');
  const replaceButton = document.getElementById('replaceImage');
  const removeButton = document.getElementById('removeImage');
  const predictButton = document.getElementById('predictUpload');

  let selectedFile = null;
  let objectUrl = null;

  function setMessage(text, kind) {
    message.textContent = text || '';
    message.className = 'inline-message' + (kind ? ' ' + kind : '');
  }

  function clearPreview() {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl); // Avoid memory leaks on repeated uploads.
      objectUrl = null;
    }
    selectedFile = null;
    preview.removeAttribute('src');
    preview.classList.remove('visible');
    fileInput.value = '';
    replaceButton.hidden = true;
    removeButton.hidden = true;
    predictButton.disabled = true;
  }

  function handleFile(file) {
    if (!file) return;
    const extension = (file.name.split('.').pop() || '').toLowerCase();
    if (!ALLOWED_TYPES.includes(file.type) && !ALLOWED_EXTENSIONS.includes(extension)) {
      clearPreview();
      setMessage('Unsupported file type. Please choose a PNG, JPG or JPEG image.', 'error');
      return;
    }
    if (file.size > MAX_BYTES) {
      clearPreview();
      setMessage('Image is too large. Maximum size is 8 MB.', 'error');
      return;
    }
    if (file.size === 0) {
      clearPreview();
      setMessage('The selected file is empty.', 'error');
      return;
    }
    clearPreview();
    selectedFile = file;
    objectUrl = URL.createObjectURL(file);
    preview.src = objectUrl;
    preview.classList.add('visible');
    replaceButton.hidden = false;
    removeButton.hidden = false;
    predictButton.disabled = false;
    message.className = 'inline-message success';
    message.textContent = `Loaded: ${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
  }

  browseButton.addEventListener('click', (event) => {
    event.stopPropagation();
    fileInput.click();
  });

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));

  ['dragenter', 'dragover'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add('drag-over');
    });
  });
  ['dragleave', 'drop'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove('drag-over');
    });
  });
  dropzone.addEventListener('drop', (event) => {
    const file = event.dataTransfer && event.dataTransfer.files[0];
    handleFile(file);
  });

  replaceButton.addEventListener('click', (event) => {
    event.stopPropagation();
    fileInput.click();
  });
  removeButton.addEventListener('click', () => {
    clearPreview();
    setMessage('Image removed.', 'success');
  });

  return {
    getBlob() { return Promise.resolve(selectedFile); },
    hasContent() { return Boolean(selectedFile); },
    reset() {
      clearPreview();
      setMessage('');
    }
  };
})();
