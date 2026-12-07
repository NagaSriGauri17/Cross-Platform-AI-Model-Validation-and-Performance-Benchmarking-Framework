import json
import os

from jinja2 import Environment

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>AI Model Validation Report</title>
<style>
body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#1a1a1a}
h1{margin-bottom:.2rem} h2{margin-top:2rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.5rem 0}
th,td{border:1px solid #ddd;padding:.35rem .6rem;text-align:left} th{background:#f4f4f4}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.PASS,.passed{color:#0a7d33;font-weight:600} .FAIL,.ERROR,.failed{color:#b3261e;font-weight:600}
.skipped{color:#8a6d00;font-weight:600}
.badge{display:inline-block;padding:.3rem .8rem;border-radius:6px;font-size:1.2rem;font-weight:700}
.badge.PASS{background:#e3f5e9} .badge.FAIL{background:#fbe4e2}
.muted{color:#666;font-size:.85rem} code{background:#f4f4f4;padding:0 .25rem}
</style></head><body>
<h1>AI Model Validation Report</h1>
<p class="muted">ResNet-50 (PyTorch to ONNX) &middot; generated {{ r.generated_at }}</p>
<p>Overall validation: <span class="badge {{ r.overall }}">{{ r.overall }}</span></p>

<h2>Summary</h2>
<table>
<tr><th>Tests executed</th><th>Passed</th><th>Failed</th><th>Skipped</th><th>Numerical checks passed</th></tr>
<tr><td class="num">{{ r.tests.total }}</td><td class="num">{{ r.tests.passed }}</td>
<td class="num">{{ r.tests.failed }}</td><td class="num">{{ r.tests.skipped }}</td>
<td class="num">{{ r.validation.passed }} / {{ r.validation.total }}</td></tr>
</table>
{% if r.validation.load_failures %}<p class="FAIL">Backends that failed to load: {{ r.validation.load_failures|join(", ") }}</p>{% endif %}

<h2>Environment</h2>
<table>
{% for k, v in r.environment.items() %}<tr><th>{{ k }}</th><td>{{ v }}</td></tr>{% endfor %}
</table>

<h2>Model</h2>
<table>
{% for k, v in r.model.items() %}<tr><th>{{ k }}</th><td>{{ v }}</td></tr>{% endfor %}
</table>

<h2>Test results by file</h2>
<table>
<tr><th>Test file</th><th>Passed</th><th>Failed</th><th>Skipped</th></tr>
{% for f, c in r.tests.by_file.items() %}
<tr><td>{{ f }}</td><td class="num">{{ c.passed }}</td><td class="num">{{ c.failed }}</td><td class="num">{{ c.skipped }}</td></tr>
{% endfor %}
</table>

<h2>Numerical validation vs. reference (torch_cpu, FP32)</h2>
<p class="muted">{{ r.validation.note }}</p>
<table>
<tr><th>Backend</th><th>Batch</th><th>Max abs err</th><th>Mean abs err</th><th>Top-1 agree</th><th>Top-5 overlap</th><th>Tolerance (atol)</th><th>Result</th></tr>
{% for v in r.validation.rows %}
<tr><td>{{ v.backend }}</td><td class="num">{{ v.batch_size }}</td>
<td class="num">{% if v.max_abs_err is not none %}{{ "%.2e"|format(v.max_abs_err) }}{% else %}-{% endif %}</td>
<td class="num">{% if v.mean_abs_err is not none %}{{ "%.2e"|format(v.mean_abs_err) }}{% else %}-{% endif %}</td>
<td class="num">{% if v.top1_agreement is not none %}{{ "%.2f"|format(v.top1_agreement) }}{% else %}-{% endif %}</td>
<td class="num">{% if v.top5_overlap is not none %}{{ "%.2f"|format(v.top5_overlap) }}{% else %}-{% endif %}</td>
<td class="num">{{ "%.0e"|format(v.atol) }}</td><td class="{{ v.status }}">{{ v.status }}</td></tr>
{% endfor %}
</table>

<h2>Performance benchmark</h2>
{% if r.benchmark %}
<p class="muted">From a separate run of benchmark.py (not re-run by main.py). {{ r.benchmark.environment.timing }};
{{ r.benchmark.environment.warmup }} warm-up runs, {{ r.benchmark.environment.iters }} timed runs, median of {{ r.benchmark.environment.repeats }} repeats.</p>
<table>
<tr><th>Backend</th><th>Batch</th><th>Mean ms</th><th>p95 ms</th><th>Throughput img/s (median)</th><th>min</th><th>max</th></tr>
{% for b in r.benchmark.results %}
<tr><td>{{ b.backend }}</td><td class="num">{{ b.batch_size }}</td><td class="num">{{ "%.1f"|format(b.mean_ms) }}</td>
<td class="num">{{ "%.1f"|format(b.p95_ms) }}</td><td class="num">{{ "%.1f"|format(b.throughput_median) }}</td>
<td class="num">{{ "%.1f"|format(b.throughput_min) }}</td><td class="num">{{ "%.1f"|format(b.throughput_max) }}</td></tr>
{% endfor %}
</table>
{% else %}<p class="muted">No benchmark results found. Run <code>python benchmark.py</code> first.</p>{% endif %}

<h2>Failures</h2>
{% if r.tests.failures %}
<table><tr><th>Test</th><th>Message</th></tr>
{% for f in r.tests.failures %}<tr><td>{{ f.file }}::{{ f.name }}</td><td>{{ f.message }}</td></tr>{% endfor %}
</table>
{% else %}<p>No test failures.</p>{% endif %}
</body></html>
"""


def write_reports(report, out_dir="reports"):
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/validation_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    html = Environment(autoescape=True).from_string(TEMPLATE).render(r=report)
    with open(f"{out_dir}/validation_report.html", "w") as f:
        f.write(html)
