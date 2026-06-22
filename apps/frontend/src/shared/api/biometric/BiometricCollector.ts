import { type BiometricPoint, type EventType, type PointerType } from '@human-metrics/shared-types';

export class BiometricCollector {
    private externalId: string;
    private deviceId: string;
    private worker: Worker;
    private lastPoint: { x: number; y: number; t: number } | null = null;
    private onChunk?: (count: number) => void;
    private finishTimer: number | null = null;

    private handlePointerEvent = (event: PointerEvent) => {
        this.worker.postMessage({ type: 'ADD_POINT', data: this.normalize(event) });
    };

    private handleClick = (event: MouseEvent) => {
        this.worker.postMessage({
            type: 'ADD_POINT',
            data: {
                ...this.normalize(event),
                type: 'click' as EventType,
            },
        });
    };

    constructor(externalId: string, deviceId: string, onChunk?: (count: number) => void) {
        this.externalId = externalId;
        this.deviceId = deviceId;
        this.onChunk = onChunk;
        this.worker = new Worker(new URL('./biometric.worker.ts', import.meta.url), { type: 'module' });
        this.initListeners();
    }

    destroy() {
        window.removeEventListener('pointermove', this.handlePointerEvent);
        window.removeEventListener('pointerdown', this.handlePointerEvent);
        window.removeEventListener('pointerup', this.handlePointerEvent);
        window.removeEventListener('click', this.handleClick);
        this.worker.terminate();
        if (this.finishTimer !== null) window.clearTimeout(this.finishTimer);
    }

    finish(): Promise<void> {
        this.worker.postMessage({ type: 'FLUSH' });
        return new Promise((resolve) => {
            this.finishTimer = window.setTimeout(() => {
                this.destroy();
                resolve();
            }, 350);
        });
    }

    private initListeners() {
        window.addEventListener('pointermove', this.handlePointerEvent);
        window.addEventListener('pointerdown', this.handlePointerEvent);
        window.addEventListener('pointerup', this.handlePointerEvent);
        window.addEventListener('click', this.handleClick);

        this.worker.onmessage = (event) => {
            if (event.data.type === 'FLUSH') {
                const sent = window.sendBiometricChunk({
                    externalId: this.externalId,
                    deviceId: this.deviceId,
                    timestamp: Date.now(),
                    points: event.data.payload,
                });
                if (sent) this.onChunk?.(event.data.payload.length);
            }
        };
    }

    private normalize(event: PointerEvent | MouseEvent): BiometricPoint {
        const x = event.clientX / window.innerWidth;
        const y = event.clientY / window.innerHeight;
        const t = performance.now();
        const pointer = event as PointerEvent;

        let v = 0;
        if (this.lastPoint) {
            const dx = x - this.lastPoint.x;
            const dy = y - this.lastPoint.y;
            const dt = t - this.lastPoint.t;
            v = dt > 0 ? Math.sqrt(dx * dx + dy * dy) / dt : 0;
        }

        this.lastPoint = { x, y, t };

        return {
            x,
            y,
            t,
            v,
            type: event.type.replace('pointer', '') as EventType,
            p: Number.isFinite(pointer.pressure) ? parseFloat(pointer.pressure.toFixed(4)) : 0,
            pt: (pointer.pointerType || 'mouse') as PointerType,
            target: this.targetSignature(event.target),
        };
    }

    private targetSignature(target: EventTarget | null): string {
        if (!(target instanceof HTMLElement)) {
            return 'unknown';
        }
        const tag = target.tagName.toLowerCase();
        const role = target.getAttribute('role') || '';
        const inputType = target instanceof HTMLInputElement ? target.type : '';
        let depth = 0;
        let parent: HTMLElement | null = target.parentElement;
        while (parent && depth < 12) {
            depth += 1;
            parent = parent.parentElement;
        }
        const interactive = /^(a|button|input|select|textarea)$/.test(tag) || Boolean(role);
        return `tag=${tag}|role=${role}|type=${inputType}|depth=${depth}|interactive=${Number(interactive)}`;
    }
}
