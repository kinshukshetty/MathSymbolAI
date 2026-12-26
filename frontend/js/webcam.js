/* webcam.js — MediaDevices camera preview, capture, retake and stop. */

window.MathSymbolWebcam = (function () {
  'use strict';

  const video = document.getElementById('webcamVideo');
  const captureCanvas = document.getElementById('captureCanvas');
  const captureContext = captureCanvas.getContext('2d');
  const preview = document.getElementById('webcamPreview');
  const sidePreview = document.getElementById('webcamSidePreview');
  const placeholder = document.getElementById('cameraPlaceholder');
  const message = document.getElementById('cameraMessage');

  const startButton = document.getElementById('startCamera');
  const captureButton = document.getElementById('captureFrame');
  const retakeButton = document.getElementById('retakeFrame');
  const stopButton = document.getElementById('stopCamera');
  const predictButton = document.getElementById('predictWebcam');

  let stream = null;
  let capturedBlob = null;

  function setMessage(text, kind) {
    message.textContent = text || '';
    message.className = 'inline-message' + (kind ? ' ' + kind : '');
  }

  function updateControls() {
    const cameraOn = Boolean(stream);
    const hasCapture = Boolean(capturedBlob);
    video.classList.toggle('active', cameraOn && !hasCapture);
    placeholder.classList.toggle('hidden', cameraOn || hasCapture);
    preview.classList.toggle('visible', hasCapture);
    startButton.disabled = cameraOn;
    captureButton.disabled = !cameraOn || hasCapture;
    retakeButton.disabled = !hasCapture;
    stopButton.disabled = !cameraOn && !hasCapture;
    predictButton.disabled = !hasCapture;
  }

  function stop(showNotice) {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
    }
    video.srcObject = null;
    capturedBlob = null;
    preview.removeAttribute('src');
    sidePreview.removeAttribute('src');
    setMessage(showNotice ? 'Camera stopped.' : '', showNotice ? 'success' : '');
    updateControls();
  }

  async function start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setMessage('Camera access is unavailable in this browser or requires HTTPS / localhost.', 'error');
      return;
    }
    setMessage('Requesting camera permission…');
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      video.srcObject = stream;
      await video.play();
      capturedBlob = null;
      setMessage('Camera ready. Position the handwritten symbol in view.', 'success');
      updateControls();
    } catch (error) {
      stream = null;
      if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
        setMessage('Camera permission was denied. Allow camera access in your browser settings, or use Upload instead.', 'error');
      } else if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
        setMessage('No camera was found on this device. Try Canvas Drawing or Image Upload.', 'error');
      } else {
        setMessage('Could not start the camera: ' + error.message, 'error');
      }
      updateControls();
    }
  }

  function capture() {
    if (!stream) return;
    captureContext.fillStyle = '#ffffff';
    captureContext.fillRect(0, 0, captureCanvas.width, captureCanvas.height);
    captureContext.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    captureCanvas.toBlob((blob) => {
      if (!blob) {
        setMessage('Could not capture a frame. Try again.', 'error');
        return;
      }
      capturedBlob = blob;
      const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.92);
      preview.src = dataUrl;
      sidePreview.src = dataUrl;
      setMessage('Frame captured. Click "Recognise Symbol" to classify it.', 'success');
      updateControls();
    }, 'image/jpeg', 0.92);
  }

  function retake() {
    capturedBlob = null;
    preview.removeAttribute('src');
    sidePreview.removeAttribute('src');
    setMessage(stream ? 'Camera is live again.' : 'Start the camera to capture again.');
    updateControls();
  }

  startButton.addEventListener('click', start);
  captureButton.addEventListener('click', capture);
  retakeButton.addEventListener('click', retake);
  stopButton.addEventListener('click', () => stop(true));

  updateControls();

  return {
    getBlob() { return Promise.resolve(capturedBlob); },
    hasContent() { return Boolean(capturedBlob); },
    reset: retake,
    stop
  };
})();
