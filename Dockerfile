FROM node:20-alpine

WORKDIR /app
RUN npm install -g serve

COPY dist ./dist

EXPOSE 10000
CMD ["sh", "-c", "serve -s dist -l ${PORT:-10000}"]
