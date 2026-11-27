import os
import re
import shutil
import subprocess

PHASE5_DIR = os.path.abspath("phase5")

def clean_html_math(html_path):
    with open(html_path, "r", encoding="utf-8") as f:
        s = f.read()

    # Replace inline LaTeX math tokens in poster_a3.html with clean HTML typography
    replacements = [
        (r"\$L_1 \\to L_2 \\to L_3\$", "<i>L</i><sub>1</sub> &rarr; <i>L</i><sub>2</sub> &rarr; <i>L</i><sub>3</sub>"),
        (r"\$\\times\$", "&times;"),
        (r"\$T\{=\}20\\text\{ s\}\$", "<i>T</i> = 20 s"),
        (r"\$70\\text\{ s\}\$", "70 s"),
        (r"\$k\{=\}4\$", "<i>k</i> = 4"),
        (r"\$\\alpha\{=\}0\.50\$", "&alpha; = 0.50"),
        (r"\$\\alpha\{=\}0\.60\$", "&alpha; = 0.60"),
        (r"\$\\alpha\{=\}0\.55\$", "&alpha; = 0.55"),
        (r"\$3\.5\\times\$", "3.5&times;"),
        (r"\$2\.5\\times\$", "2.5&times;"),
        (r"\$\\mu=1\.5\\text\{ s\}\$", "&mu; = 1.5 s"),
        (r"\$p_\{\\text\{diag\}\}\$", "<i>p</i><sub>diag</sub>"),
        (r"\$p_\\text\{diag\}\$", "<i>p</i><sub>diag</sub>"),
        (r"\$p_\{\\text\{hal\}\}\$", "<i>p</i><sub>hal</sub>"),
        (r"\$p_\\text\{hal\}\$", "<i>p</i><sub>hal</sub>"),
        (r"\$p_\{\\text\{hal\}\} \\ge 0\.20\$", "<i>p</i><sub>hal</sub> &ge; 0.20"),
        (r"\$\\ge 95\\%\$", "&ge; 95%"),
        (r"\$\\text\{TRT\} \+ 10\\text\{ s\}\$", "TRT + 10 s"),
        (r"\$\\delta\$", "&delta;"),
        (r"\$h_v^\{\(k\)\} = \\sigma\\!\\left\(W^\{\(k\)\}\\!\\cdot\\text\{CONCAT\}\\!\\left\(h_v^\{\(k-1\)\}, \\text\{MEAN\}_\{u\\in\\mathcal\{N\}\(v\)\} h_u^\{\(k-1\)\}\\right\)\\right\)\$",
         "<i>h</i><sub><i>v</i></sub><sup>(<i>k</i>)</sup> = &sigma;(<i>W</i><sup>(<i>k</i>)</sup> &middot; CONCAT(<i>h</i><sub><i>v</i></sub><sup>(<i>k</i>&minus;1)</sup>, MEAN<sub><i>u</i>&isin;<i>N</i>(<i>v</i>)</sub> <i>h</i><sub><i>u</i></sub><sup>(<i>k</i>&minus;1)</sup>))"),
        (r"\$K\{=\}4\$", "<i>K</i> = 4"),
        (r"\$\\Delta G \\ge 0\$", "&Delta;<i>G</i> &ge; 0"),
        (r"\$N\{=\}201/360\$", "<i>N</i> = 201/360"),
        (r"\$\\delta\{=\}0\.72, 0\.59, 0\.88, 0\.53\$", "&delta; = 0.72, 0.59, 0.88, 0.53"),
        (r"\$p\{<\}10\^\{-3\}\$", "<i>p</i> &lt; 10<sup>&minus;3</sup>"),
        (r"\$\\rho\{=\}0\.763\$", "&rho; = 0.763"),
        (r"\$\\tau\{=\}0\.667\$", "&tau; = 0.667"),
        (r"\$23\.0\\%\\to 0\.0\\%\$", "23.0% &rarr; 0.0%"),
        (r"\$46\.9\\%\\to 18\.7\\%\$", "46.9% &rarr; 18.7%"),
        (r"\$\+2,002\\text\{ ms\}\$", "+2,002 ms"),
        (r"\\texttt\{infeasible\\_or\\_adversarial\}", "<code>infeasible_or_adversarial</code>"),
        (r"\$p\{=\}0\.28, 1\.0, 1\.0\$", "<i>p</i> = 0.28, 1.0, 1.0"),
        (r"\(-\)", "&minus;"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(s)
    print("Cleaned math typography in", html_path)

def build_verification_html():
    md_path = os.path.join(PHASE5_DIR, "CONTENT_VERIFICATION_SHEET.md")
    html_path = os.path.join(PHASE5_DIR, "content_verification_sheet.html")
    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    body_parts = []
    in_table = False
    in_list = False
    for line in lines:
        if line.startswith("# "):
            body_parts.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("## "):
            if in_table:
                body_parts.append("</tbody></table>")
                in_table = False
            if in_list:
                body_parts.append("</ul>")
                in_list = False
            body_parts.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-:") for c in cells):
                continue
            if not in_table:
                body_parts.append("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                body_parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        elif line.startswith("- ") or line.startswith("  - "):
            if not in_list:
                body_parts.append("<ul>")
                in_list = True
            body_parts.append(f"<li>{line.lstrip('- ')}</li>")
        elif line.strip() == "---":
            if in_table:
                body_parts.append("</tbody></table>")
                in_table = False
            if in_list:
                body_parts.append("</ul>")
                in_list = False
            body_parts.append("<hr/>")
        elif line.strip():
            body_parts.append(f"<p>{line}</p>")

    if in_table:
        body_parts.append("</tbody></table>")
    if in_list:
        body_parts.append("</ul>")

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Phase 5 Content Verification Sheet</title>
<style>
  @page {{ size: A4 landscape; margin: 12mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; font-size: 11px; color: #1A202C; line-height: 1.4; }}
  h1 {{ color: #16325C; font-size: 18px; border-bottom: 3px solid #D69E2E; padding-bottom: 6px; }}
  h2 {{ color: #16325C; font-size: 14px; margin-top: 14px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 10px; }}
  th {{ background: #16325C; color: #FFFFFF; padding: 5px 6px; text-align: left; }}
  td {{ border-bottom: 1px solid #CBD5E0; padding: 4px 6px; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #F7FAFC; }}
  code {{ background: #EDF2F7; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
{''.join(body_parts)}
</body>
</html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print("Generated", html_path)
    return html_path

def find_browser_exe():
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("Neither Chrome nor Edge found")

def render_outputs():
    browser = find_browser_exe()
    print("Using browser:", browser)

    poster_html = os.path.join(PHASE5_DIR, "poster_a3.html")
    standee_html = os.path.join(PHASE5_DIR, "standee_2.5x5ft.html")
    verif_html = build_verification_html()

    clean_html_math(poster_html)

    poster_pdf = os.path.join(PHASE5_DIR, "CL-ANM_Poster_A3.pdf")
    standee_pdf = os.path.join(PHASE5_DIR, "CL-ANM_Standee_2.5x5ft.pdf")
    verif_pdf = os.path.join(PHASE5_DIR, "CONTENT_VERIFICATION_SHEET.pdf")

    poster_png = os.path.join(PHASE5_DIR, "CL-ANM_Poster_A3.png")
    standee_png = os.path.join(PHASE5_DIR, "CL-ANM_Standee_2.5x5ft.png")

    for html_file, pdf_file in [
        (poster_html, poster_pdf),
        (standee_html, standee_pdf),
        (verif_html, verif_pdf),
    ]:
        uri = "file:///" + html_file.replace("\\", "/")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_file}",
            uri,
        ]
        subprocess.run(cmd, check=True)
        print("Exported PDF:", pdf_file, os.path.getsize(pdf_file), "bytes")

    # Also capture high-DPI screenshots at exact canvas dimensions
    for html_file, png_file, w, h in [
        (poster_html, poster_png, 1587, 1122),
        (standee_html, standee_png, 900, 1800),
    ]:
        uri = "file:///" + html_file.replace("\\", "/")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={w},{h}",
            f"--screenshot={png_file}",
            uri,
        ]
        subprocess.run(cmd, check=True)
        print("Exported 2x PNG:", png_file, os.path.getsize(png_file), "bytes")

    # Copy PDFs to workspace root for immediate access
    shutil.copy2(poster_pdf, "CL-ANM_Poster_A3.pdf")
    shutil.copy2(standee_pdf, "CL-ANM_Standee_2.5x5ft.pdf")
    shutil.copy2(verif_pdf, "CONTENT_VERIFICATION_SHEET.pdf")
    print("Synced PDFs to root directory.")

if __name__ == "__main__":
    render_outputs()
