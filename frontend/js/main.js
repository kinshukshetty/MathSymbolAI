/* main.js — shared UI state, theme, navigation, tabs and health check. */

window.MathSymbolApp = (function () {
  'use strict';

  const app = {
    activeTab: 'canvas',
    toastTimer: null,

    showToast(message) {
      const toast = document.getElementById('toast');
      if (!toast) return;
      toast.textContent = message;
      toast.hidden = false;
      clearTimeout(this.toastTimer);
      this.toastTimer = setTimeout(() => { toast.hidden = true; }, 3800);
    },

    setActiveTab(tabName) {
      this.activeTab = tabName;
      document.querySelectorAll('.tab').forEach((button) => {
        const selected = button.dataset.tab === tabName;
        button.classList.toggle('active', selected);
        button.setAttribute('aria-selected', String(selected));
      });
      document.querySelectorAll('.tab-panel').forEach((panel) => {
        panel.classList.toggle('active', panel.id === 'panel-' + tabName);
      });
      // Stop the webcam when the user leaves the webcam tab to save resources.
      if (tabName !== 'webcam' && window.MathSymbolWebcam) {
        window.MathSymbolWebcam.stop(false);
      }
    },

    async checkHealth() {
      const dot = document.getElementById('statusDot');
      const text = document.getElementById('statusText');
      try {
        const response = await fetch('/api/health');
        const data = await response.json();
        if (response.ok && data.model_loaded) {
          dot.className = 'status-dot online';
          text.textContent = `Model online · ${data.num_classes} classes`;
          document.getElementById('classCountMetric').textContent = String(data.num_classes);
        } else {
          dot.className = 'status-dot offline';
          text.textContent = 'Model unavailable — run the training pipeline';
          this.showToast(data.error || 'The trained CNN is not available yet.');
        }
      } catch (error) {
        dot.className = 'status-dot offline';
        text.textContent = 'Backend offline';
      }
    },

    initTheme() {
      const saved = localStorage.getItem('mathsymbol-theme');
      if (saved === 'light' || saved === 'dark') {
        document.documentElement.setAttribute('data-theme', saved);
      }
      const toggle = document.getElementById('themeToggle');
      toggle.textContent = document.documentElement.getAttribute('data-theme') === 'light' ? '☾' : '☀';
      toggle.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme');
        const next = current === 'light' ? 'dark' : 'light';
        document.documentElement.setAttribute('data-theme', next);
        localStorage.setItem('mathsymbol-theme', next);
        toggle.textContent = next === 'light' ? '☾' : '☀';
      });
    },

    initNavigation() {
      const navToggle = document.getElementById('navToggle');
      const navLinks = document.getElementById('navLinks');
      navToggle.addEventListener('click', () => {
        const open = navLinks.classList.toggle('open');
        navToggle.setAttribute('aria-expanded', String(open));
      });
      document.querySelectorAll('.nav-links a').forEach((link) => {
        link.addEventListener('click', () => navLinks.classList.remove('open'));
      });

      document.querySelectorAll('.tab').forEach((button) => {
        button.addEventListener('click', () => this.setActiveTab(button.dataset.tab));
      });
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    app.initTheme();
    app.initNavigation();
    app.checkHealth();
  });

  window.addEventListener('beforeunload', () => {
    if (window.MathSymbolWebcam) window.MathSymbolWebcam.stop(false);
  });

  return app;
})();
