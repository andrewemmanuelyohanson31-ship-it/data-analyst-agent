# App design

Black and white, no emojis, one logo. The goal is a calm analysis tool that looks finished.

## References

Each reference does one job. Principles are borrowed, not layouts, text or identity.

| Reference | Principle borrowed | Where it's used |
|---|---|---|
| claude.ai | A narrow reading column. The user's message is a grey bubble on the right, the assistant's answer is plain text on the page. The empty screen asks one question and offers a few starting points. | Chat column (max 820 px), message styles, empty state with sample cards and suggested questions |
| chatgpt.com | A quiet sidebar for everything that isn't the conversation, in labelled groups. One rounded input pinned to the bottom. | Sidebar sections (Data, Quick actions, Model), chat input |
| linear.app | Monochrome precision: 1 px hairlines instead of shadows, small grey labels, tight type, one accent (here black). | Borders, section labels, buttons, the Steps panel, tables |

## Tokens

| Token | Value |
|---|---|
| Ink | `#0A0A0A` (logo colour, text, primary buttons) |
| Page | `#FFFFFF` |
| Sidebar | `#FAFAFA` |
| Surface (user bubble, inputs) | `#F5F5F5` |
| Hairline | `#E5E5E5` |
| Muted text | `#737373` (4.7:1 on white) |
| Font | Inter (OFL, bundled in `static/`), falling back to the system sans |
| Radius | 10 px (cards, inputs), 8 px (buttons), 18 px (message bubble) |

Charts use ink and greys (`agent/tools.py`). The correlation heatmap keeps its two-colour scale because colour
there shows whether a correlation is positive or negative.

## Logo

`assets/logo.svg` (ink), `assets/logo-white.svg`, `assets/wordmark.svg`. The app icon (`assets/icon.png`,
`icon.ico`) is drawn by `launch.draw_logo()` from the same 64-unit geometry: a chat bubble with an antenna, two
6×8 pill eyes, and three rising 5-unit bars with 3-unit gaps, knocked out of one shape. One colour only.
