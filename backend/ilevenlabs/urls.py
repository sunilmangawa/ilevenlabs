import mimetypes
from pathlib import Path

from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.http import FileResponse, Http404
from django.urls import include, path, re_path


def serve_astro_page(request, route=""):
    """Serve built Astro static site directly when running Django as a single server."""
    dist_dir = Path(settings.FRONTEND_DIST_DIR).resolve()
    if not dist_dir.exists():
        raise Http404("Frontend dist not built yet.")

    clean = route.strip("/")
    candidates = [
        dist_dir / clean if clean else dist_dir / "index.html",
        dist_dir / clean / "index.html",
        dist_dir / f"{clean}.html",
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        # Path traversal guard
        if not str(resolved).startswith(str(dist_dir)):
            raise Http404("Invalid path.")
        if resolved.is_file():
            ctype, _ = mimetypes.guess_type(str(resolved))
            if resolved.suffix == ".wasm":
                ctype = "application/wasm"
            resp = FileResponse(open(resolved, "rb"), content_type=ctype or "application/octet-stream")
            if "_astro/" in str(resolved) or resolved.suffix in (".wasm", ".svg", ".webp", ".woff2"):
                resp["Cache-Control"] = "public, max-age=31536000, immutable"
            else:
                resp["Cache-Control"] = "public, max-age=300"
            return resp

    index_fallback = dist_dir / "index.html"
    if index_fallback.is_file():
        return FileResponse(open(index_fallback, "rb"), content_type="text/html; charset=utf-8")
    raise Http404("Page not found.")


urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", include("studio.urls")),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

urlpatterns += [
    re_path(r"^(?P<route>.*)$", serve_astro_page, name="frontend"),
]
