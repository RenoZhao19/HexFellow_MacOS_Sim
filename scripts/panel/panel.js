// Shared by every page: status polling, actions and the stop button. The open page
// is also the operator heartbeat that live control depends on.
(() => {
  const names = {connection:'Connection check', zero:'Arm check', trajectory:'Trajectory', home:'Return to zero', teleop:'Teleop', compliance:'Compliance', grasp:'Grasp Object', export:'Export'};
  const $ = id => document.getElementById(id);
  const headers = {'Content-Type':'application/json', 'X-NEXT-Token':window.PANEL_TOKEN};
  const listeners = [];
  const panel = window.panel = {state:null, error:'', onUpdate: f => listeners.push(f), $, names};
  const current = location.pathname === '/' ? '/connection' : location.pathname;
  document.querySelectorAll('#panel-bar nav a').forEach(a => {
    if (a.getAttribute('href') === current) a.setAttribute('aria-current', 'page');
  });
  function update() {
    const s = panel.state;
    if (s) {
      const ok = s.connection.confirmed;
      $('panel-link').textContent = ok ? 'Connected' : 'Not connected';
      $('panel-link').className = 'chip ' + (ok ? 'good' : 'warning');
      $('panel-activity').textContent = panel.error || (s.activity ? names[s.activity] + ' running' : '');
      $('panel-stop').disabled = !s.activity || ['connection', 'export'].includes(s.activity);
      const setup = s.setup && s.setup.mapping_error;
      $('panel-setup').textContent = setup || '';
      $('panel-setup').hidden = !setup;
    }
    if (!panel.online) $('panel-activity').textContent = 'The panel is not responding';
    listeners.forEach(f => f(s));
  }
  async function refresh() {
    try {
      const result = await fetch('/api/panel', {cache:'no-store', headers, signal:AbortSignal.timeout(2000)});
      if (!result.ok) throw Error();
      panel.state = await result.json();
      panel.online = true;
    } catch { panel.online = false; }
    update();
  }
  panel.send = async (action, extra = {}) => {
    panel.error = '';
    try {
      const result = await fetch('/api/panel', {method:'POST', headers, body:JSON.stringify({action, ...extra})});
      const data = await result.json();
      if (!result.ok) throw Error(data.error || 'Request failed');
      panel.state = data;
      update();
      return true;
    } catch (error) {
      panel.error = error.message;
      update();
      return false;
    }
  };
  $('panel-stop').onclick = () => panel.send('stop');
  panel.online = true;
  const loop = async () => { await refresh(); setTimeout(loop, panel.state && ['teleop','zero','compliance'].includes(panel.state.activity) ? 150 : 500); };
  document.addEventListener('DOMContentLoaded', loop);
})();
