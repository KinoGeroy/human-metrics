export type EventType = 'move' | 'down' | 'up' | 'scroll' | 'click';
export type PointerType = 'mouse' | 'touch' | 'pen';

export interface BiometricPoint {
    x: number;      // Нормализованная координата [0..1]
    y: number;      // Нормализованная координата [0..1]
    t: number;      // Timestamp (ms)
    v: number;      // Мгновенная скорость
    type: EventType;// Тип события
    p?: number;       // pressure (сокращаем до p для экономии места в JSONB)
    pt: PointerType;  // pointerType
    target?: string; // ID или тег элемента (напр. 'login-btn', 'input-email')
}

export interface BiometricChunk {
    externalId: string;      // ID сессии (uuid), чтобы Prisma сделала upsert
    deviceId: string;        // Для анализа кроссплатформенности (Desktop/Mobile)
    points: BiometricPoint[]; // Массив точек, накопленных за интервал (например, за 1 сек)
    timestamp: number;       // Время отправки пакета
}


export interface ServerResponse {
    status: 'ok' | 'error';
    trustScore?: number; // Наш будущий Trust Score [cite: 101]
    message?: string;
}