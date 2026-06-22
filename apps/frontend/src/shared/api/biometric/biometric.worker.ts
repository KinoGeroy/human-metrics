import { type BiometricPoint, } from '@human-metrics/shared-types';

let buffer: BiometricPoint[] = [];
const CHUNK_SIZE = 50; // Отправляем каждые 50 точек

self.onmessage = (event: MessageEvent) => {
    const { type, data } = event.data;

    if (type === 'ADD_POINT') {
        buffer.push(data);

        if (buffer.length >= CHUNK_SIZE) {
            flush();
        }
    }
    if (type === 'FLUSH') {
        flush();
    }
};

function flush() {
    if (buffer.length === 0) return;

    // Передаем накопленное в основной поток
    self.postMessage({ type: 'FLUSH', payload: [...buffer] });
    buffer = [];
}

// Запасной таймер: если движений мало, всё равно шлем данные раз в секунду
setInterval(flush, 1000);
