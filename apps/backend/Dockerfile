FROM node:20-alpine AS builder
WORKDIR /app

COPY packages/shared-types ./packages/shared-types
COPY apps/backend/package*.json ./

RUN npm install --ignore-scripts=false --workspaces=false

RUN mkdir -p node_modules/@human-metrics && \
    ln -s /app/packages/shared-types node_modules/@human-metrics/shared-types

COPY apps/backend/prisma ./prisma/
COPY apps/backend/prisma.config.ts ./prisma.config.ts
RUN npx prisma generate

COPY apps/backend/src ./src
COPY apps/backend/tsconfig.json ./tsconfig.json
COPY apps/backend/nest-cli.json ./nest-cli.json

RUN npm run build
RUN npm prune --production

FROM node:20-alpine
WORKDIR /app
ENV NODE_ENV=production

COPY --from=builder /app/dist ./dist
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/package*.json ./
COPY --from=builder /app/prisma ./prisma
COPY --from=builder /app/prisma.config.ts ./prisma.config.ts

EXPOSE 3000
CMD ["sh", "-c", "npx prisma migrate deploy && node dist/main"]