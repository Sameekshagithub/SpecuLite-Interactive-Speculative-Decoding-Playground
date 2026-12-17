import html

STYLES = {
    "accepted": ("#d5f5df", "#17663a", "✓"),
    "rejected": ("#ffd6e0", "#a3123f", "✗"),
    "discarded": ("#eeeaf0", "#6d6472", "–"),
    "target": ("#e6dcff", "#4b2a9b", "★"),
}


def render_rounds(rounds, tokenizer):
    rows = []
    for i, events in enumerate(rounds, 1):
        chips = ""
        for token, status in events:
            bg, fg, mark = STYLES[status]
            text = html.escape(tokenizer.decode([token]).replace("\n", "↵"))
            chips += (f'<span title="{status}" style="display:inline-block;margin:3px;'
                      f'padding:4px 10px;border-radius:12px;background:{bg};color:{fg}">'
                      f'{mark} {text}</span>')
        rows.append(f"<div><b>Round {i}</b> {chips}</div>")
    return "".join(rows)
