"""Look of the Streamlit app: colours, animations and the little house drawing.

Nothing here affects predictions. Animations stop for people who ask their
device to reduce motion.
"""
import base64

from icons import ICONS

PLUM = "#3D1F3F"
BERRY = "#B4235A"
BLUSH = "#F7A8C4"
LAVENDER = "#B9A6E8"
MINT = "#7FCBB0"
BUTTER = "#FFD66B"

# Streamlit removes inline drawings, so the house is sent as an image that
# carries its own animation rules.
SVG_STYLE = """<style>
.glow { animation: glow 2.8s ease-in-out infinite; }
.house { animation: bob 4s ease-in-out infinite; }
.twinkle { animation: twinkle 2.4s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }
.t2 { animation-delay: .8s; }
.t3 { animation-delay: 1.6s; }
@keyframes glow { 0%,100% { opacity: .5; } 50% { opacity: 1; } }
@keyframes bob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }
@keyframes twinkle { 0%,100% { transform: scale(.5); opacity: .35; } 50% { transform: scale(1); opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .glow, .house, .twinkle { animation: none; } }
</style>"""

CSS = """
<style>
.stApp {
  background:
    radial-gradient(900px 420px at 8% -5%, #FFE3EF 0%, transparent 65%),
    radial-gradient(800px 380px at 100% 0%, #EDE6FF 0%, transparent 60%),
    #FFF9FC;
}
.block-container { max-width: 1040px; padding-top: 4.8rem; }

.hero { display: flex; gap: 28px; align-items: center; justify-content: space-between;
  background: #FFFFFF; border: 2px solid #F6D3E3; border-radius: 32px; padding: 26px 34px; }
.hero h1 { margin: 0; padding: 0; font-size: 2.45rem; line-height: 1.15; color: #3D1F3F;
  font-family: Fredoka, Nunito, sans-serif; }
.hero p { margin: 10px 0 0; font-size: 1.08rem; color: #6B4A6E; max-width: 34rem; }
.hero > img { flex: 0 0 auto; width: 220px; height: auto; }

.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 16px 0 4px; }
.step { display: flex; gap: 12px; align-items: center; border-radius: 22px; padding: 14px 16px; }
.step b { display: grid; place-items: center; width: 46px; height: 46px; border-radius: 16px;
  background: #FFFFFF; flex: 0 0 auto; }
.step img.ico { width: 28px; height: 28px; }
.hero img.title-ico { width: 38px; height: 38px; vertical-align: -6px; }
.mood img.mood-ico { width: 28px; height: 28px; vertical-align: -5px; margin-right: 4px; }
.step span { color: #3D1F3F; font-weight: 600; line-height: 1.3; }
.step:nth-child(1) { background: #FDE4EF; }
.step:nth-child(2) { background: #EEE8FD; }
.step:nth-child(3) { background: #DFF4EC; }

.mood { display: flex; gap: 22px; align-items: center; border-radius: 28px; padding: 18px 26px;
  margin: 6px 0; animation: pop .55s cubic-bezier(.2,1.4,.4,1) both; }
.mood > img { width: 128px; height: auto; flex: 0 0 auto; }
.mood h3 { margin: 0; padding: 0; font-size: 1.35rem; color: #3D1F3F; font-family: Fredoka, sans-serif; }
.mood p { margin: 6px 0 0; color: #4F3352; font-size: 1.02rem; }
.mood.high { background: #FFE1EA; border: 2px solid #F7A8C4; }
.mood.low  { background: #DDF5EA; border: 2px solid #9FDCC3; }
.mood.same { background: #EFEAFE; border: 2px solid #C9BBF2; }

[data-testid="stMetric"] { background: #FFFFFF; border: 2px solid #F6D3E3 !important;
  border-radius: 24px !important; padding: 16px 20px !important; }
[data-testid="stMetricValue"] { font-family: Fredoka, sans-serif; color: #B4235A; }
[data-testid="stForm"] { background: #FFFFFF; border: 2px solid #F6D3E3; border-radius: 28px; }
[role="tablist"] { gap: 8px; }
[role="tab"] { background: #FFFFFF; border: 2px solid #F6D3E3; border-radius: 999px !important;
  padding: 6px 18px !important; transition: transform .15s ease, background .15s ease; }
[role="tab"]:hover { transform: translateY(-2px); }
[role="tab"][aria-selected="true"] { background: #B4235A; border-color: #B4235A; }
[role="tab"][aria-selected="true"] * { color: #FFFFFF !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
.react-aria-SelectionIndicator { display: none; }


@keyframes pop { from { transform: scale(.92); opacity: 0; } to { transform: scale(1); opacity: 1; } }

@media (max-width: 720px) {
  .hero { flex-direction: column; text-align: center; padding: 22px; }
  .hero h1 { font-size: 1.9rem; }
  .steps { grid-template-columns: 1fr; }
  .mood { flex-direction: column; text-align: center; }
}
@media (prefers-reduced-motion: reduce) {
  .mood { animation: none !important; }
  [role="tab"] { transition: none; }
}
</style>
"""


def icon(name: str, css_class: str = "ico") -> str:
    """An icon as an image, because Streamlit removes inline drawings."""
    encoded = base64.b64encode(ICONS[name].encode()).decode()
    return f'<img class="{css_class}" src="data:image/svg+xml;base64,{encoded}" alt="">'


def sparkle(x: int, y: int, size: int, colour: str, extra: str = "") -> str:
    s = size
    return (f'<path class="twinkle {extra}" fill="{colour}" d="M{x} {y - s}Q{x} {y} {x + s} {y}'
            f'Q{x} {y} {x} {y + s}Q{x} {y} {x - s} {y}Q{x} {y} {x} {y - s}Z"/>')


def house_svg(window: str, face: str) -> str:
    """A small house with glowing windows. `face` is 'happy', 'calm' or 'wow'."""
    mouth = {
        "happy": '<path d="M91 119q9 9 18 0" fill="none" stroke="#3D1F3F" stroke-width="3" stroke-linecap="round"/>',
        "calm": '<path d="M92 122h16" stroke="#3D1F3F" stroke-width="3" stroke-linecap="round"/>',
        "wow": '<circle cx="100" cy="122" r="5" fill="#3D1F3F"/>',
    }[face]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 170" width="200" height="170">'
        f'{SVG_STYLE}<g class="house">'
        '<path d="M32 80L100 24l68 56z" fill="#F7A8C4" stroke="#3D1F3F" stroke-width="3" stroke-linejoin="round"/>'
        '<rect x="45" y="78" width="110" height="78" rx="10" fill="#FFFFFF" stroke="#3D1F3F" stroke-width="3"/>'
        f'<g class="glow" fill="{window}"><rect x="58" y="90" width="26" height="22" rx="6"/>'
        '<rect x="116" y="90" width="26" height="22" rx="6"/></g>'
        '<circle cx="89" cy="108" r="3" fill="#3D1F3F"/><circle cx="111" cy="108" r="3" fill="#3D1F3F"/>'
        '<circle cx="80" cy="119" r="5" fill="#F7A8C4"/><circle cx="120" cy="119" r="5" fill="#F7A8C4"/>'
        f'{mouth}'
        '<rect x="88" y="134" width="24" height="22" rx="8" fill="#B9A6E8"/>'
        '</g><path d="M18 160h164" stroke="#3D1F3F" stroke-width="3" stroke-linecap="round"/>'
        f'{sparkle(24, 40, 11, BUTTER)}{sparkle(176, 36, 9, LAVENDER, "t2")}{sparkle(168, 118, 7, BLUSH, "t3")}'
        '</svg>'
    )
    encoded = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="A little house with glowing windows">'


HERO = f"""
<div class="hero">
  <div>
    <h1>Tomorrow's electricity, today {icon("bulb", "title-ico")}</h1>
    <p>See how many units your home is likely to use tomorrow, so a big bill never sneaks up on you.</p>
  </div>
  {house_svg(BUTTER, "happy")}
</div>
<div class="steps">
  <div class="step"><b>{icon("note")}</b><span>Share your last 7 days of units</span></div>
  <div class="step"><b>{icon("weather")}</b><span>Add tomorrow's weather and your home</span></div>
  <div class="step"><b>{icon("sparkle")}</b><span>See tomorrow's units and a friendly tip</span></div>
</div>
"""

MOODS = {
    "high": ("#FF9A3C", "wow", "Heads up, tomorrow looks busier",
             "Try running fewer heavy things together: ACs, iron, water pump."),
    "low": (MINT, "happy", "Lovely, a lighter day ahead",
            "You are likely to use less than your recent average. Keep it up!"),
    "same": (BUTTER, "calm", "A normal day for your home",
             "Tomorrow looks about the same as your last 7 days."),
}


def mood_card(mood: str) -> str:
    window, face, title, tip = MOODS[mood]
    return (f'<div class="mood {mood}">{house_svg(window, face)}'
            f'<div><h3>{icon(mood, "mood-ico")} {title}</h3><p>{tip}</p></div></div>')
