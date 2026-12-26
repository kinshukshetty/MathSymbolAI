/* canvas.js — mouse + touch drawing, brush controls, undo and eraser. */

window.MathSymbolCanvas = (function () {
  'use strict';

  const canvas = document.getElementById('drawCanvas');
  const context = canvas.getContext('2d');
  const hint = document.getElementById('canvasHint');
  const preview = document.getElementById('canvasPreview');
  const brushSlider = document.getElementById('brushSize');
  const brushValue = document.getElementById('brushSizeValue');
  const penButton = document.getElementById('toolPen');
  const eraserButton = document.getElementById('toolEraser');
  const predictButton = document.getElementById('predictCanvas');

  let mode = 'pen';                // 'pen' or 'eraser'
  let brushSize = Number(brushSlider.value);
  let strokes = [];                // All completed strokes (for undo)
  let currentStroke = null;
  let isDrawing = false;

  function fillBackground() {
    context.fillStyle = '#ffffff';
    context.fillRect(0, 0, canvas.width, canvas.height);
  }

  function redrawAllStrokes() {
    fillBackground();
    strokes.forEach(drawStroke);
    if (currentStroke) drawStroke(currentStroke);
  }

  function drawStroke(stroke) {
    if (!stroke.points.length) return;
    context.save();
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.lineWidth = stroke.points[0].size;
    context.strokeStyle = stroke.mode === 'eraser' ? '#ffffff' : '#111827';
    context.beginPath();
    const first = stroke.points[0];
    context.moveTo(first.x, first.y);
    if (stroke.points.length === 1) {
      // A quick tap/dot should still leave a visible mark.
      context.lineTo(first.x + 0.1, first.y + 0.1);
    } else {
      for (let i = 1; i < stroke.points.length; i++) {
        context.lineTo(stroke.points[i].x, stroke.points[i].y);
      }
    }
    context.stroke();
    context.restore();
  }

  function updatePreviewAndState() {
    const hasContent = strokes.length > 0;
    hint.classList.toggle('hidden', hasContent);
    predictButton.disabled = !hasContent;
    if (hasContent) {
      preview.src = canvas.toDataURL('image/png');
      preview.classList.add('visible');
    } else {
      preview.removeAttribute('src');
      preview.classList.remove('visible');
    }
  }

  // Map a pointer event to canvas coordinates (canvas may be scaled by CSS).
  function getPosition(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left) * (canvas.width / rect.width),
      y: (event.clientY - rect.top) * (canvas.height / rect.height)
    };
  }

  canvas.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    const position = getPosition(event);
    isDrawing = true;
    currentStroke = {
      mode: mode,
      points: [{ x: position.x, y: position.y, size: mode === 'eraser' ? brushSize * 2.2 : brushSize }]
    };
    drawStroke(currentStroke);
    hint.classList.add('hidden');
  });

  canvas.addEventListener('pointermove', (event) => {
    if (!isDrawing || !currentStroke) return;
    event.preventDefault();
    const position = getPosition(event);
    currentStroke.points.push({
      x: position.x,
      y: position.y,
      size: mode === 'eraser' ? brushSize * 2.2 : brushSize
    });
    drawStroke(currentStroke);
  });

  function finishStroke() {
    if (!isDrawing || !currentStroke) return;
    isDrawing = false;
    strokes.push(currentStroke);
    currentStroke = null;
    updatePreviewAndState();
  }

  canvas.addEventListener('pointerup', finishStroke);
  canvas.addEventListener('pointercancel', finishStroke);

  brushSlider.addEventListener('input', () => {
    brushSize = Number(brushSlider.value);
    brushValue.textContent = brushSize + ' px';
  });

  penButton.addEventListener('click', () => {
    mode = 'pen';
    penButton.classList.add('active');
    eraserButton.classList.remove('active');
  });

  eraserButton.addEventListener('click', () => {
    mode = 'eraser';
    eraserButton.classList.add('active');
    penButton.classList.remove('active');
  });

  document.getElementById('undoStroke').addEventListener('click', () => {
    strokes.pop();
    redrawAllStrokes();
    updatePreviewAndState();
  });

  document.getElementById('clearCanvas').addEventListener('click', () => {
    strokes = [];
    currentStroke = null;
    redrawAllStrokes();
    updatePreviewAndState();
  });

  fillBackground();
  updatePreviewAndState();

  return {
    getBlob() {
      return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    },
    hasContent() {
      return strokes.length > 0;
    },
    reset() {
      strokes = [];
      currentStroke = null;
      redrawAllStrokes();
      updatePreviewAndState();
    }
  };
})();
