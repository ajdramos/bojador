# site/ — landing page (bojador.dev)

Single static `index.html`, no build, no JS, no external fonts (system serif).
`CNAME` = custom domain.

## Deploy (dia 0)
Opção simples — branch `gh-pages`:
```
git subtree push --prefix site origin gh-pages   # ou copiar site/* para a raiz de um branch gh-pages
```
Depois: GitHub repo → Settings → Pages → Source = branch `gh-pages` (/root).
DNS do `bojador.dev`: CNAME/ALIAS para `ajdramos.github.io` (o CNAME file trata
do resto). Editar o link "Paper" no index.html quando o PDF/arXiv existir.
