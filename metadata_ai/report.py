"""The HTML summary of a run."""

import os
from collections import Counter

from .tools import render_template, xml_escape
from .ui import console, esc


def write_run_report(root_folder, run_log):
    """Write a dark-mode HTML summary report for the completed run.

    Parameters
    ----------
    root_folder : str
        Directory where ``metadata-ai-report.html`` is written.
    run_log : dict
        Accumulated run data from ``process_archive``.
    """
    photos  = run_log.get('photos', [])
    totals  = run_log.get('totals', {})
    settings = run_log.get('settings', {})

    # ── Derived stats ────────────────────────────────────────────────────────
    # Top keywords
    keyword_counts: Counter = Counter()
    for p in photos:
        if p.get('tags'):
            for kw in p['tags'].split(','):
                kw = kw.strip().lower()
                if kw:
                    keyword_counts[kw] += 1
    top_keywords = keyword_counts.most_common(30)

    # Places
    place_counts: Counter = Counter()
    for p in photos:
        if p.get('geo_label'):
            place_counts[p['geo_label'].strip()] += 1
    top_places = place_counts.most_common(20)

    # Decade distribution
    decade_counts: Counter = Counter()
    for p in photos:
        if p.get('decade') is not None:
            decade_counts[p['decade']] += 1
    decades_sorted = sorted(decade_counts.items())

    # Setting breakdown
    indoor  = sum(1 for p in photos if p.get('setting') == 'indoor')
    outdoor = sum(1 for p in photos if p.get('setting') == 'outdoor')

    # Flash breakdown
    flash_yes = sum(1 for p in photos if p.get('flash') == 'yes')
    flash_no  = sum(1 for p in photos if p.get('flash') == 'no')

    # Per-folder table
    folder_stats: dict = {}
    for p in photos:
        fn = p.get('folder', '?')
        if fn not in folder_stats:
            folder_stats[fn] = {'scanned': 0, 'dated': 0, 'tagged': 0}
        folder_stats[fn]['scanned'] += 1
        if p.get('date'):
            folder_stats[fn]['dated'] += 1
        elif p.get('tags') or p.get('scene'):
            folder_stats[fn]['tagged'] += 1

    # Duration
    dur = run_log.get('duration_seconds', 0)
    if dur >= 3600:
        dur_str = f"{dur // 3600}h {(dur % 3600) // 60}m"
    elif dur >= 60:
        dur_str = f"{dur // 60}m {dur % 60}s"
    else:
        dur_str = f"{dur}s"

    # ── HTML helpers ─────────────────────────────────────────────────────────
    def pct_bar(value, total, color='var(--green)'):
        """Inline SVG progress bar."""
        w = round(value / total * 100, 1) if total else 0
        return (
            f'<div class="bar-wrap"><div class="bar-fill" '
            f'style="width:{w}%;background:{color}"></div></div>'
        )

    # ── Sections ─────────────────────────────────────────────────────────────

    # Run summary cards
    total_scanned = totals.get('scanned', len(photos))
    summary_cards = ""
    for label, value, color in [
        ("Scanned",       total_scanned,                    "var(--text)"),
        ("Dated",         totals.get('date_written', 0),    "var(--green)"),
        ("Tagged",        totals.get('tagged_no_date', 0),  "var(--teal)"),
        ("Review queue",  totals.get('reviewed', 0),        "var(--amber)"),
        ("Nothing written", totals.get('nothing_written',0),"var(--red)"),
        ("Failed",        totals.get('failed', 0),          "var(--red)"),
        ("Already dated", totals.get('already_dated', 0),   "var(--dim)"),
        ("After cutoff",  totals.get('cutoff_skip', 0),     "var(--dim)"),
    ]:
        summary_cards += (
            f'<div class="stat-card">'
            f'<div class="stat-num" style="color:{color}">{value}</div>'
            f'<div class="stat-lbl">{label}</div>'
            f'</div>'
        )

    # Decade chart
    decade_html = ""
    if decades_sorted:
        max_d = max(v for _, v in decades_sorted) or 1
        for decade, count in decades_sorted:
            w = round(count / max_d * 100, 1)
            decade_html += (
                f'<div class="chart-row">'
                f'<div class="chart-label">{decade}s</div>'
                f'<div class="chart-bar-wrap">'
                f'<div class="chart-bar" style="width:{w}%">{count}</div>'
                f'</div></div>'
            )
    else:
        decade_html = '<p class="empty">No dated photos recorded.</p>'

    # Keyword cloud
    kw_html = ""
    if top_keywords:
        max_kw = top_keywords[0][1] or 1
        for kw, count in top_keywords:
            size = round(0.75 + (count / max_kw) * 1.25, 2)
            opacity = round(0.55 + (count / max_kw) * 0.45, 2)
            kw_html += (
                f'<span class="kw-tag" style="font-size:{size}em;opacity:{opacity}" '
                f'title="{count} photos">{xml_escape(kw)} '
                f'<span class="kw-count">{count}</span></span>'
            )
    else:
        kw_html = '<p class="empty">No keywords recorded.</p>'

    # Places list
    places_html = ""
    if top_places:
        for place, count in top_places:
            bar = pct_bar(count, top_places[0][1], 'var(--teal)')
            map_url = f"https://www.openstreetmap.org/search?query={place.replace(' ', '+')}"
            places_html += (
                f'<div class="place-row">'
                f'<a class="place-name" href="{xml_escape(map_url)}" target="_blank">{xml_escape(place)}</a>'
                f'{bar}'
                f'<span class="place-count">{count}</span>'
                f'</div>'
            )
    else:
        places_html = '<p class="empty">No locations identified.</p>'

    # Setting / flash mini-stats
    setting_html = ""
    total_setting = indoor + outdoor
    if total_setting:
        setting_html = (
            f'<div class="mini-stat"><span class="ms-label">Indoor</span>'
            f'<span class="ms-val">{indoor}</span>{pct_bar(indoor, total_setting)}</div>'
            f'<div class="mini-stat"><span class="ms-label">Outdoor</span>'
            f'<span class="ms-val">{outdoor}</span>{pct_bar(outdoor, total_setting, "var(--teal)")}</div>'
        )
    total_flash = flash_yes + flash_no
    if total_flash:
        setting_html += (
            f'<div class="mini-stat"><span class="ms-label">Flash used</span>'
            f'<span class="ms-val">{flash_yes}</span>{pct_bar(flash_yes, total_flash)}</div>'
            f'<div class="mini-stat"><span class="ms-label">No flash</span>'
            f'<span class="ms-val">{flash_no}</span>{pct_bar(flash_no, total_flash, "var(--teal)")}</div>'
        )
    if not setting_html:
        setting_html = '<p class="empty">No setting data recorded.</p>'

    # Per-folder table
    folder_rows = ""
    for fname, stats in sorted(folder_stats.items()):
        pct = round(stats['dated'] / stats['scanned'] * 100) if stats['scanned'] else 0
        folder_rows += (
            f'<tr><td class="td-name">{xml_escape(fname)}</td>'
            f'<td class="td-num">{stats["scanned"]}</td>'
            f'<td class="td-num green">{stats["dated"]}</td>'
            f'<td class="td-num teal">{stats["tagged"]}</td>'
            f'<td class="td-pct">{pct}%</td></tr>'
        )
    folder_table_html = (
        f'<table class="folder-table"><thead>'
        f'<tr><th>Folder</th><th>Scanned</th><th>Dated</th><th>Tagged</th><th>% dated</th></tr>'
        f'</thead><tbody>{folder_rows}</tbody></table>'
        if folder_rows else '<p class="empty">No folder data.</p>'
    )

    # Settings summary
    s = settings
    opt_parts = []
    if s.get('recursive'):        opt_parts.append('recursive')
    if s.get('folder_consensus'): opt_parts.append('consensus')
    if s.get('xmp_only'):         opt_parts.append('xmp-only')
    if not s.get('skip_dated', True): opt_parts.append('redate')
    if run_log.get('dry_run'):    opt_parts.append('dry-run')
    opts_html = ' '.join(f'<span class="tag">{o}</span>' for o in opt_parts) or '<span class="dim">none</span>'
    geo_line_html = (
        f'<div class="setting-row"><span>Geo confidence</span>'
        f'<span>≥{s.get("geo_confidence_threshold", 7)}/10</span></div>'
    ) if s.get('enable_geo') else ''

    settings_html = (
        f'<div class="settings-grid">'
        f'<div class="setting-row"><span>Model</span><span>{xml_escape(run_log.get("model",""))}</span></div>'
        f'<div class="setting-row"><span>Cutoff year</span><span>before {s.get("cutoff_year","")}</span></div>'
        f'<div class="setting-row"><span>Date confidence</span><span>≥{s.get("confidence_threshold","")}/10</span></div>'
        f'<div class="setting-row"><span>Geotagging</span><span>{"yes" if s.get("enable_geo") else "no"}</span></div>'
        f'{geo_line_html}'
        f'<div class="setting-row"><span>Options</span><span>{opts_html}</span></div>'
        f'<div class="setting-row"><span>Started</span><span>{run_log.get("started","")}</span></div>'
        f'<div class="setting-row"><span>Finished</span><span>{run_log.get("finished","")}</span></div>'
        f'<div class="setting-row"><span>Duration</span><span>{dur_str}</span></div>'
        f'</div>'
    )

    # ── Full HTML ─────────────────────────────────────────────────────────────
    html = render_template(
        "report.html",
        folder=xml_escape(root_folder),
        started=xml_escape(run_log.get('started', '')),
        summary_cards=summary_cards,
        decade_html=decade_html,
        setting_html=setting_html,
        kw_html=kw_html,
        places_html=places_html,
        folder_table_html=folder_table_html,
        settings_html=settings_html,
    )

    report_path = os.path.join(root_folder, "metadata-ai-report.html")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)
        console.print(f"\n[bold green]✓ Run report:[/bold green] {esc(report_path)}")
    except Exception as e:
        console.print(f"[yellow]⚠ Could not write run report: {esc(e)}[/yellow]")
