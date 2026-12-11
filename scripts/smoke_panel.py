#!/usr/bin/env python3
"""Check the panel in Chromium without discovering, connecting to or moving hardware.

Run after setup: .venv/bin/python scripts/smoke_panel.py
Requires Playwright and its Chromium browser; results go to runs/ci-panel.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[1]
PAGES = {
    'connection': ('confirm', 'zero-left', 'zero-right', 'calibrate-left',
                   'calibrate-right', 'clear-left', 'clear-right'),
    'trajectory': (),
    'teleop': ('home', 'start', 'hold', 'resume', 'finish', 'cancel',
               'record-start', 'record-stop'),
    'compliance': ('monitor', 'start', 'resume', 'hold', 'finish', 'cancel'),
    'grasp': ('confirm-target', 'plan', 'start-pickup', 'stop-pickup', 'supported'),
}


def wait_for_server(process, url):
    deadline = time.monotonic() + 45
    local_http = build_opener(ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('Panel exited before startup; see server.log')
        try:
            with local_http.open(url + '/api/panel', timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            time.sleep(.1)
    raise TimeoutError('Panel did not start within 45 seconds; see server.log')


def stop_server(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def check_scenario(browser, expect, name, settings, output):
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    result = dict(scenario=name, passed=False, pages=[], browser_errors=[], blocked_requests=[])
    with tempfile.TemporaryDirectory(prefix='hexfellow-panel-smoke-') as temporary:
        config = Path(temporary) / 'panel.json'
        config.write_text(json.dumps(settings))
        with socket.socket() as reservation:
            reservation.bind(('127.0.0.1', 0))
            port = reservation.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        command = [sys.executable, '-u', str(ROOT / 'scripts/preview_next_trajectories.py'),
                   '--serve', '--port', str(port), '--panel-config', str(config),
                   '--recordings', str(Path(temporary) / 'recordings')]
        context = page = None
        with (directory / 'server.log').open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, NO_PROXY='*', no_proxy='*'))
            try:
                wait_for_server(process, url)
                context = browser.new_context(viewport={'width': 1440, 'height': 1000})

                def reads_only(route):
                    request = route.request
                    if request.method != 'GET' or not request.url.startswith(url + '/'):
                        result['blocked_requests'].append(f'{request.method} {request.url}')
                        route.abort()
                    elif request.url.endswith('/favicon.ico'):
                        route.fulfill(status=204)
                    else:
                        route.continue_()

                context.route('**/*', reads_only)
                page = context.new_page()
                page.on('pageerror', lambda error: result['browser_errors'].append(str(error)))
                page.on('console', lambda message: result['browser_errors'].append(message.text)
                        if message.type == 'error' else None)
                for section, commands in PAGES.items():
                    response = page.goto(f'{url}/{section}', wait_until='domcontentloaded')
                    if response is None or response.status != 200:
                        raise AssertionError(f'{section} did not load successfully')
                    page.wait_for_function('window.panel && panel.online && panel.state !== null')
                    heading = 'Grasp Object' if section == 'grasp' else section.title()
                    expect(page.get_by_role('heading', name=heading, exact=True)).to_be_visible()
                    expect(page.locator('#panel-link')).to_have_text('Not connected')
                    expect(page.locator('#panel-stop')).to_be_disabled()
                    notice = page.locator('#panel-setup')
                    if name == 'empty':
                        expect(notice).to_be_visible()
                        expect(notice).to_contain_text('Robot mapping is not configured')
                    else:
                        expect(notice).to_be_hidden()
                    for command_id in commands:
                        expect(page.locator('#' + command_id)).to_be_disabled()
                    if section == 'trajectory':
                        expect(page.locator('#gallery')).to_have_value('')
                        expect(page.get_by_text('Connection, Teleop and Compliance need none.',
                                                exact=False)).to_be_visible()
                        if page.locator('video').count():
                            raise AssertionError('A gallery was loaded in the gallery-free scenario')
                    if section == 'teleop':
                        expect(page.locator('#feedback')).not_to_be_checked()
                    if name == 'configured' and section in ('teleop', 'compliance'):
                        choices = page.locator('#checkpoint option').evaluate_all(
                            '(options) => options.map(option => option.value)')
                        if settings['checkpoint'] not in choices:
                            raise AssertionError('Bundled NEXT checkpoint is absent from model choices')
                    page.screenshot(path=str(directory / f'{section}.png'), full_page=True)
                    result['pages'].append(section)
                if result['browser_errors'] or result['blocked_requests']:
                    raise AssertionError('Browser errors or unexpected requests; see result.json')
                result['passed'] = True
            except Exception as error:
                result['failure'] = f'{type(error).__name__}: {error}'
                if page is not None:
                    try:
                        page.screenshot(path=str(directory / 'failure.png'), full_page=True)
                    except Exception:
                        pass
            finally:
                try:
                    if context is not None:
                        context.close()
                finally:
                    stop_server(process)
                    (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def check_dashboard(browser, expect, output):
    """A stalled read must time out, hide live values and recover on the next read."""
    from next_hardware_ui import Shared, start_server

    directory = output / 'dashboard-recovery'
    directory.mkdir(parents=True, exist_ok=True)
    result = dict(scenario='dashboard-recovery', passed=False, browser_errors=[], blocked_requests=[])
    shared = Shared()
    server = start_server(shared, port=0)
    url = f'http://127.0.0.1:{server.server_port}'
    context = browser.new_context(viewport={'width': 1440, 'height': 1000})
    pending, reads = [], []
    recovering = False

    def publish(value):
        arm = dict(raw_norm_nm=value, corrected_norm_nm=value / 2)
        shared.publish(dict(phase='ready', elapsed_s=value, estimator_age_s=.01,
                            mode='monitor', execute=False, left=arm, right=arm))

    def reads_only(route):
        request = route.request
        if request.method != 'GET' or not request.url.startswith(url + '/'):
            result['blocked_requests'].append(f'{request.method} {request.url}')
            route.abort()
        elif request.url.endswith('/favicon.ico'):
            route.fulfill(status=204)
        elif request.url.endswith('/state'):
            reads.append(request.url)
            if len(reads) == 1 or recovering:
                publish(1.25 if recovering else 1.)
                route.continue_()
            else:
                # No response: the second request must be aborted by the page.
                # Hold its retry too, so the disconnected state can be inspected.
                pending.append(route)
        else:
            route.continue_()

    context.route('**/*', reads_only)
    page = context.new_page()
    page.on('pageerror', lambda error: result['browser_errors'].append(str(error)))
    try:
        page.goto(url, wait_until='domcontentloaded')
        expect(page.locator('#left-raw')).to_have_text('1.000')
        page.screenshot(path=str(directory / 'live.png'), full_page=True)
        expect(page.locator('#phase')).to_have_text('Disconnected', timeout=7000)
        expect(page.locator('#left-raw')).to_have_text('—')
        expect(page.locator('#right-raw')).to_have_text('—')
        page.screenshot(path=str(directory / 'disconnected.png'), full_page=True)
        # Wait through the page's retry delay, without a Python sleep that would
        # prevent Playwright's route callbacks from being dispatched.
        deadline = time.monotonic() + 3
        while len(pending) < 2 and time.monotonic() < deadline:
            page.wait_for_timeout(25)
        if len(pending) < 2:
            raise AssertionError('The dashboard did not retry its stalled request')
        recovering = True
        publish(1.25)
        pending[-1].continue_()
        expect(page.locator('#phase')).to_have_text('Ready')
        expect(page.locator('#left-raw')).to_have_text('1.250')
        expect(page.locator('#right-raw')).to_have_text('1.250')
        page.screenshot(path=str(directory / 'recovered.png'), full_page=True)
        if result['browser_errors'] or result['blocked_requests']:
            raise AssertionError('Unexpected dashboard error/request; see result.json')
        result['passed'] = True
    except Exception as error:
        result['failure'] = f'{type(error).__name__}: {error}'
    finally:
        result['state_requests'] = len(reads)
        try:
            context.close()
        finally:
            server.shutdown()
            server.server_close()
            (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/ci-panel')
    args = parser.parse_args()
    profile = json.loads((ROOT / 'deployments/eecs206a/configs/local/panel.json').read_text())
    settings = {key: profile[key] for key in ('mapping', 'checkpoint')}
    missing = [value for value in settings.values() if not (ROOT / value).is_file()]
    if missing:
        parser.error('Run bash scripts/setup_panel.sh --deployment eecs206a first; missing: '
                     + ', '.join(missing))
    from playwright.sync_api import expect, sync_playwright

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            for name, configuration in (('empty', {}), ('configured', settings)):
                result = check_scenario(browser, expect, name, configuration, output)
                results.append(result)
                print(f'{name}: {"PASS" if result["passed"] else result.get("failure", "FAIL")}')
            result = check_dashboard(browser, expect, output)
            results.append(result)
            print(f'dashboard-recovery: {"PASS" if result["passed"] else result.get("failure", "FAIL")}')
        finally:
            browser.close()
            (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    return 0 if all(result['passed'] for result in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
