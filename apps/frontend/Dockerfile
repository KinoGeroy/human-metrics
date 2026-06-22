FROM node:20-alpine AS builder
WORKDIR /app

COPY packages/shared-types ./packages/shared-types
COPY apps/frontend/package*.json ./

RUN npm install

RUN mkdir -p node_modules/@human-metrics && \
    ln -s /app/packages/shared-types node_modules/@human-metrics/shared-types

COPY apps/frontend/src ./src
COPY apps/frontend/public ./public
COPY apps/frontend/index.html ./index.html
COPY apps/frontend/tsconfig.json ./tsconfig.json
COPY apps/frontend/tsconfig.app.json ./tsconfig.app.json
COPY apps/frontend/tsconfig.node.json ./tsconfig.node.json
COPY apps/frontend/vite.config.ts ./vite.config.ts

RUN npm run build

FROM nginx:stable-alpine
COPY --from=builder /app/dist /usr/share/nginx/html
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
