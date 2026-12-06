# The web app is static: HTML, CSS and ES modules, no build step and no dependencies.
# nginx serves it; Cloud Run passes the port in $PORT, which the template picks up at start.
#
# Build and run locally:
#   docker build -t yip-app app/
#   docker run --rm -p 8080:8080 -e PORT=8080 yip-app
FROM nginx:1.27-alpine

# envsubst (in the base image) renders templates/*.template into conf.d at container start.
COPY nginx.conf.template /etc/nginx/templates/default.conf.template

# NOT DEPLOYABLE ON ITS OWN. Since the demo harness, `app/js/api.js` calls `/v1/...` for
# every screen -- the model-health page included -- so this image serves a site where every
# page stops at an error. It is kept because the policy and caching rules below are the ones
# `yip-api` will serve the same files under (`tools/demo/server.py` already repeats them);
# it becomes usable when something answers `/v1`, which is plan slice S9.
COPY index.html account.html dashboard.html parent.html library.html mailbox.html dev.html \
    /usr/share/nginx/html/
COPY themes/ /usr/share/nginx/html/themes/
COPY css/ /usr/share/nginx/html/css/
COPY js/ /usr/share/nginx/html/js/
COPY fixtures/ /usr/share/nginx/html/fixtures/
COPY fonts/ /usr/share/nginx/html/fonts/

ENV PORT=8080
EXPOSE 8080

# nginx:alpine's own entrypoint renders the template, then runs nginx in the foreground.
