#!/usr/bin/env python3
"""Convierte docs/informe.md en docs/salida/informe.docx con pandoc (pypandoc).

Uso (desde la raíz del repo o desde docs/):
    .venv/bin/python docs/generar_word.py

- Estilos: se heredan del Word original (docs/original/informe_v3.docx) mediante
  --reference-doc. Si pandoc falla con ese archivo, se usa docs/reference.docx;
  para crearlo manualmente:
      pandoc -o docs/reference.docx --print-default-data-file reference.docx
- Se genera tabla de contenido (--toc); en Word hay que actualizarla (clic derecho > Actualizar campo).
- --resource-path=docs permite resolver las imágenes de img/.
- Los comentarios HTML (<!-- ACTUALIZAR: ... -->) los descarta pandoc en docx.
"""
import re, shutil, sys, zipfile
from pathlib import Path
import pypandoc

DOCS = Path(__file__).resolve().parent
ENTRADA = DOCS / "informe.md"
SALIDA = DOCS / "salida" / "informe.docx"
REF_ORIGINAL = DOCS / "original" / "informe_v3.docx"
REF_ALTERNA = DOCS / "reference.docx"


def convertir(ref):
    args = ["--toc", "--toc-depth=3", "-M", "toc-title=Índice", "-M", "lang=es-PE", f"--resource-path={DOCS}"]
    if ref and ref.exists():
        args.append(f"--reference-doc={ref}")
    pypandoc.convert_file(str(ENTRADA), "docx", format="gfm", outputfile=str(SALIDA),
                          extra_args=args, cworkdir=str(DOCS))


def posprocesar():
    """Mueve el índice (que pandoc pone al inicio) a después de la portada, con salto de página,
    y elimina del zip las imágenes heredadas del documento de referencia que no se usan."""
    tmp = SALIDA.with_suffix(".tmp")
    with zipfile.ZipFile(SALIDA) as zin:
        doc = zin.read("word/document.xml").decode("utf-8")
        rels = zin.read("word/_rels/document.xml.rels").decode("utf-8")
        m = re.search(r"\s*<w:sdt>.*?</w:sdt>", doc, flags=re.S)
        pos = doc.find('<w:bookmarkStart w:id="', doc.find("2026 - 02"))
        if m and pos > 0:
            sdt = m.group(0).strip()
            salto = '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
            doc = doc[:m.start()] + doc[m.end():]
            pos = doc.find('<w:bookmarkStart w:id="', doc.find("2026 - 02"))
            doc = doc[:pos] + salto + sdt + salto + doc[pos:]
        usados = set(re.findall(r'Target="(media/[^"]+)"', rels))
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for it in zin.infolist():
                if it.filename.startswith("word/media/") and it.filename[5:] not in usados:
                    continue
                zout.writestr(it, doc if it.filename == "word/document.xml" else zin.read(it.filename))
    shutil.move(tmp, SALIDA)


def main():
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    try:
        convertir(REF_ORIGINAL)
    except RuntimeError as e:
        print(f"Fallo con {REF_ORIGINAL.name}: {e}\nReintentando con {REF_ALTERNA.name}", file=sys.stderr)
        if not REF_ALTERNA.exists():
            import subprocess
            with open(REF_ALTERNA, "wb") as f:
                subprocess.run([pypandoc.get_pandoc_path(), "--print-default-data-file", "reference.docx"],
                               stdout=f, check=True)
        convertir(REF_ALTERNA)
    posprocesar()
    with zipfile.ZipFile(SALIDA) as z:
        media = [n for n in z.namelist() if n.startswith("word/media/")]
        xml = z.read("word/document.xml").decode("utf-8")
    print(f"Generado: {SALIDA}\nImágenes incrustadas: {len(media)}")
    if "ACTUALIZAR" in xml:
        print("AVISO: hay comentarios ACTUALIZAR visibles en el docx", file=sys.stderr)


if __name__ == "__main__":
    main()
