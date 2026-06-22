// apps/frontend/src/shared/api/baseApi.ts
import { createApi, fetchBaseQuery } from '@reduxjs/toolkit/query/react';
import { type BiometricChunk, type ServerResponse } from '@human-metrics/shared-types';

export const baseApi = createApi({
    reducerPath: 'api',
    baseQuery: fetchBaseQuery({ baseUrl: '/api' }),
    endpoints: (builder) => ({
        trackMetrics: builder.query<ServerResponse, string>({
            queryFn: () => ({ data: null as unknown as ServerResponse}),
            async onCacheEntryAdded(_arg, { updateCachedData, cacheDataLoaded, cacheEntryRemoved })
            {
                const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                const wsUrl = import.meta.env.VITE_WS_URL
                    || `${wsProtocol}//${window.location.hostname}:3000/api/ws`;
                const socket = new WebSocket(wsUrl);

                try {
                    await cacheDataLoaded;

                    // Слушаем вердикты от серверного ИИ
                    socket.onmessage = (event) => {
                        const data: ServerResponse = JSON.parse(event.data);
                        updateCachedData(() => {
                            return data;
                        });
                    };

                    // Функция для отправки данных (будет вызываться воркером)
                    const sendChunk = (chunk: BiometricChunk) => {
                        if (socket.readyState === WebSocket.OPEN) {
                            // Добавляем поле event для NestJS SubscribeMessage
                            socket.send(JSON.stringify({
                                event: 'track_metrics',
                                data: chunk
                            }));
                            return true;
                        }
                        return false;
                    };

                    // Экспортируем метод отправки через window для связи с воркером (упрощенно)
                    (window as any).sendBiometricChunk = sendChunk;

                } catch (err) {
                    console.error('WSS Connection Error:', err);
                }

                await cacheEntryRemoved;
                socket.close();
            },
        }),
    }),
});

export const { useTrackMetricsQuery } = baseApi;
