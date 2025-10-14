import os
import math
import json
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, t as student_t

# Cargar .env si existe
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# --------------- Utilidades comunes ---------------

def ensure_images_dir() -> str:
    d = os.getenv("IMAGES_DIR", "imagenes")
    p = os.path.join(os.getcwd(), d)
    os.makedirs(p, exist_ok=True)
    return p

# --------------- Cálculos estadísticos ---------------

def ci_mean(mean: float, sd: float, n: int, confidence: float = 0.95, use_t: bool = True) -> Tuple[float, float]:
    if n <= 1 or sd <= 0 or not (0 < confidence < 1):
        raise ValueError("Parámetros inválidos para CI de media")
    alpha = 1 - confidence
    if use_t:
        crit = student_t.ppf(1 - alpha/2, df=n-1)
    else:
        crit = norm.ppf(1 - alpha/2)
    moe = crit * sd / math.sqrt(n)
    return mean - moe, mean + moe

def ci_prop(phat: float, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    if n <= 0 or not (0 <= phat <= 1) or not (0 < confidence < 1):
        raise ValueError("Parámetros inválidos para CI de proporción")
    alpha = 1 - confidence
    z = norm.ppf(1 - alpha/2)
    se = math.sqrt(phat * (1 - phat) / n)
    moe = z * se
    return max(0.0, phat - moe), min(1.0, phat + moe)

def test_mean(sample_mean: float, sd: float, n: int, mu0: float, tails: str = "two", use_t: bool = True) -> Tuple[float, float]:
    if n <= 1 or sd <= 0:
        raise ValueError("Parámetros inválidos para test de media")
    se = sd / math.sqrt(n)
    stat = (sample_mean - mu0) / se
    if use_t:
        df = n - 1
        if tails == "left":
            p = student_t.cdf(stat, df)
        elif tails == "right":
            p = 1 - student_t.cdf(stat, df)
        else:
            p = 2 * min(student_t.cdf(stat, df), 1 - student_t.cdf(stat, df))
    else:
        if tails == "left":
            p = norm.cdf(stat)
        elif tails == "right":
            p = 1 - norm.cdf(stat)
        else:
            p = 2 * min(norm.cdf(stat), 1 - norm.cdf(stat))
    return stat, p

def test_prop(phat: float, n: int, p0: float, tails: str = "two") -> Tuple[float, float]:
    if n <= 0 or not (0 <= phat <= 1) or not (0 <= p0 <= 1):
        raise ValueError("Parámetros inválidos para test de proporción")
    se0 = math.sqrt(p0 * (1 - p0) / n)
    if se0 == 0:
        raise ValueError("SE=0, revisa p0 y n")
    stat = (phat - p0) / se0
    if tails == "left":
        p = norm.cdf(stat)
    elif tails == "right":
        p = 1 - norm.cdf(stat)
    else:
        p = 2 * min(norm.cdf(stat), 1 - norm.cdf(stat))
    return stat, p

def percentile_inverse(p: float, mu: float, sigma: float, use_t: bool = False, df: int = 1) -> float:
    if not (0 < p < 1) or sigma <= 0:
        raise ValueError("Parámetros inválidos para percentil")
    if use_t:
        return mu + student_t.ppf(p, df) * sigma
    return norm.ppf(p, mu, sigma)

def compare_two_means(mean1: float, sd1: float, n1: int, mean2: float, sd2: float, n2: int,
                       confidence: float = 0.95, equal_var: bool = False) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    # Devuelve ((IC_low, IC_high), (t_stat, p_val_two_sided)) para diferencia mean1-mean2
    if min(n1, n2) <= 1 or min(sd1, sd2) <= 0:
        raise ValueError("Parámetros inválidos para comparación de medias")
    diff = mean1 - mean2
    alpha = 1 - confidence
    if equal_var:
        df = n1 + n2 - 2
        sp2 = ((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / df
        se = math.sqrt(sp2 * (1/n1 + 1/n2))
        crit = student_t.ppf(1 - alpha/2, df)
        tstat = diff / se
        p = 2 * min(student_t.cdf(tstat, df), 1 - student_t.cdf(tstat, df))
    else:
        se = math.sqrt(sd1**2 / n1 + sd2**2 / n2)
        # Welch-Satterthwaite df
        df = (sd1**2 / n1 + sd2**2 / n2)**2 / ((sd1**2 / n1)**2 / (n1 - 1) + (sd2**2 / n2)**2 / (n2 - 1))
        crit = student_t.ppf(1 - alpha/2, df)
        tstat = diff / se
        p = 2 * min(student_t.cdf(tstat, df), 1 - student_t.cdf(tstat, df))
    moe = crit * se
    return (diff - moe, diff + moe), (tstat, p)

def required_sample_size(margin: float, confidence: float, sigma: Optional[float] = None,
                         p: Optional[float] = None) -> int:
    if not (0 < confidence < 1) or margin <= 0:
        raise ValueError("Parámetros inválidos para tamaño de muestra")
    z = norm.ppf(1 - (1 - confidence)/2)
    if sigma is not None:
        n = (z * sigma / margin)**2
    elif p is not None:
        n = (z * math.sqrt(p * (1 - p)) / margin)**2
    else:
        raise ValueError("Proporciona sigma (media) o p (proporción)")
    return int(math.ceil(n))

# --------------- Graficado simple ---------------

def plot_ci_mean(mean: float, low: float, high: float, label: str = "CI"):
    plt.figure(figsize=(8, 3))
    plt.hlines(1, low, high, colors='tab:blue', linewidth=4)
    plt.vlines(mean, 0.8, 1.2, colors='red', linestyles='--', label='Media')
    plt.yticks([])
    plt.title(f"Intervalo de confianza {label}")
    plt.legend()
    plt.tight_layout()

def plot_test_stat(stat: float, dist: str = "t", df: Optional[float] = None, tails: str = "two"):
    xs = np.linspace(-4, 4, 1000)
    if dist == 't' and df is not None:
        ys = student_t.pdf(xs, df)
    else:
        ys = norm.pdf(xs)
    plt.figure(figsize=(9, 3))
    plt.plot(xs, ys, color='tab:blue')
    # sombrear colas según stat y tails
    if tails == 'left':
        mask = xs <= stat
    elif tails == 'right':
        mask = xs >= stat
    else:
        mask = (xs <= -abs(stat)) | (xs >= abs(stat))
    plt.fill_between(xs, 0, ys, where=mask, color='tab:orange', alpha=0.4)
    plt.vlines([stat], 0, norm.pdf(0), colors='red', linestyles='--', label='Estadístico')
    plt.title(f"Prueba ({dist}-dist)")
    plt.legend()
    plt.tight_layout()

# --------------- IA (ChatGPT) ---------------

def get_openai_api_key() -> Optional[str]:
    k = os.getenv('OPENAI_API_KEY')
    if k and k.strip():
        return k.strip()
    key = input("Pega tu OPENAI_API_KEY: ").strip()
    if not key:
        return None
    try:
        with open(os.path.join(os.getcwd(), '.env'), 'a', encoding='utf-8') as f:
            f.write(f"\nOPENAI_API_KEY={key}\n")
        print("OPENAI_API_KEY guardada en .env")
    except Exception as e:
        print("No se pudo guardar en .env:", e)
    return key


def openai_chat_complete(api_key: str, model: str, messages: list, temperature: float = 0.0) -> str:
    """
    Uso explícito del SDK moderno openai>=1.0 (OpenAI client). No intenta fallback legacy
    para evitar errores del tipo "You tried to access openai.ChatCompletion ..." cuando
    hay openai>=1.0 instalado. Asegura OPENAI_API_KEY por entorno.
    """
    os.environ['OPENAI_API_KEY'] = api_key
    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:
        raise RuntimeError("Falta el SDK moderno de OpenAI (>=1.0). Instala con: pip install openai>=1.0.0") from e

    try:
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        return (resp.choices[0].message.content or '').strip()
    except Exception as e:
        # Re-lanzar con pista del modelo usado
        raise RuntimeError(f"Fallo al invocar OpenAI con el modelo '{model}': {e}") from e


def run_ai_mode_chatgpt_extended():
    print("--- IA (ChatGPT) Extendida ---")
    api_key = get_openai_api_key()
    if not api_key:
        print("Falta OPENAI_API_KEY")
        return
    problem = input("Describe el problema (IC/test/percentil/compare/n_required):\n").strip()
    if not problem:
        print("Sin descripción")
        return

    system = (
        "Eres un asistente estadístico. Devuelve EXCLUSIVAMENTE un JSON válido con el siguiente esquema general: "
        "{\n"
        "  \"action\": \"ci\" | \"test\" | \"percentile\" | \"compare\" | \"n_required\" | \"prob\",\n"
        "  \"distribution\": \"normal\" | \"t\" | \"binomial\" | \"normal_approx\",\n"
        "  // campos por acción (solo los necesarios)\n"
        "  // ci: mean, sd, n, prop, confidence\n"
        "  // test: mean, sd, n, mu0, prop, p0, tails (left|right|two), alpha\n"
        "  // percentile: p, mu, sigma, df\n"
        "  // compare: mean1, sd1, n1, mean2, sd2, n2, equal_var (bool), confidence\n"
        "  // n_required: margin, confidence, sigma, p\n"
        "  \"plot\": boolean | null,\n"
        "  \"filename\": string | null\n"
        "}\n"
        "Usa t para medias si n es pequeño y no hay sigma poblacional. No devuelvas texto extra, sólo JSON."
    )

    models = [os.getenv('OPENAI_MODEL') or '', 'gpt-4o-mini', 'gpt-4o', 'gpt-3.5-turbo']
    text = None
    last_err = None
    for m in models:
        if not m:
            continue
        try:
            text = openai_chat_complete(api_key, m, [
                {"role": "system", "content": system},
                {"role": "user", "content": problem},
            ], temperature=0)
            print(f"Modelo OpenAI usado: {m}")
            break
        except Exception as e:
            last_err = e
            continue
    if text is None:
        print("IA no disponible.")
        if last_err:
            print("Último error:", last_err)
        return

    # Limpiar posibles fences
    s = text.strip()
    if s.startswith('```'):
        s = s.strip('`').strip()
    if s.lower().startswith('json'):
        s = s[4:].strip()

    try:
        payload = json.loads(s)
    except Exception:
        print("No se pudo parsear JSON:\n", s)
        return

    action = payload.get('action')
    distribution = payload.get('distribution', 'normal')
    plot_flag = bool(payload.get('plot') or False)
    filename = payload.get('filename') or 'resultado'

    try:
        if action == 'ci':
            confidence = float(payload.get('confidence') or 0.95)
            if 'prop' in payload and payload.get('prop') is not None:
                phat = float(payload['prop']); n = int(payload.get('n') or 0)
                low, high = ci_prop(phat, n, confidence)
                print(f"IC proporción {confidence*100:.1f}%: ({low:.4f}, {high:.4f})")
                if plot_flag:
                    # Graficar aproximación normal a phat
                    mu = phat; sigma = math.sqrt(phat*(1-phat)/n) if n>0 else 0.0
                    if sigma>0:
                        xs = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)
                        plt.figure(figsize=(8,4))
                        plt.plot(xs, norm.pdf(xs, mu, sigma))
                        plt.hlines(0.005, low, high, colors='tab:orange', linewidth=6, label='IC')
                        plt.title('IC proporción (aprox. normal)')
                        plt.legend(); plt.tight_layout()
            else:
                mean = float(payload['mean']); sd = float(payload['sd']); n = int(payload['n'])
                use_t = (distribution == 't') or (n <= 30)
                low, high = ci_mean(mean, sd, n, confidence, use_t)
                print(f"IC media {confidence*100:.1f}%: ({low:.4f}, {high:.4f})")
                if plot_flag:
                    plot_ci_mean(mean, low, high, label=f"{int(confidence*100)}%")
        elif action == 'test':
            tails = payload.get('tails', 'two')
            if 'p0' in payload and payload.get('p0') is not None:
                phat = float(payload['prop']); n = int(payload['n']); p0 = float(payload['p0'])
                stat, p = test_prop(phat, n, p0, tails)
                print(f"z = {stat:.4f}, p-value = {p:.5f}")
                plot_test_stat(stat, dist='z', tails=tails)
            else:
                mean = float(payload['mean']); sd = float(payload['sd']); n = int(payload['n']); mu0 = float(payload['mu0'])
                use_t = (distribution == 't') or (n <= 30)
                stat, p = test_mean(mean, sd, n, mu0, tails, use_t)
                print(f"{'t' if use_t else 'z'} = {stat:.4f}, p-value = {p:.5f}")
                plot_test_stat(stat, dist='t' if use_t else 'z', df=(n-1 if use_t else None), tails=tails)
        elif action == 'percentile':
            p = float(payload['p'])
            mu = float(payload.get('mu') or 0)
            sigma = float(payload.get('sigma') or 1)
            use_t = (distribution == 't')
            df = int(payload.get('df') or 1)
            x = percentile_inverse(p, mu, sigma, use_t, df)
            print(f"x al percentil {p:.2%} = {x:.6f}")
        elif action == 'compare':
            mean1=float(payload['mean1']); sd1=float(payload['sd1']); n1=int(payload['n1'])
            mean2=float(payload['mean2']); sd2=float(payload['sd2']); n2=int(payload['n2'])
            confidence=float(payload.get('confidence') or 0.95)
            equal_var=bool(payload.get('equal_var') or False)
            (low,high),(tstat,p)=compare_two_means(mean1,sd1,n1,mean2,sd2,n2,confidence,equal_var)
            print(f"IC diff {confidence*100:.1f}%: ({low:.4f}, {high:.4f})  |  t = {tstat:.4f}, p = {p:.5f}")
        elif action == 'n_required':
            margin=float(payload['margin']); confidence=float(payload.get('confidence') or 0.95)
            if 'sigma' in payload and payload.get('sigma') is not None:
                n=required_sample_size(margin, confidence, sigma=float(payload['sigma']))
            else:
                n=required_sample_size(margin, confidence, p=float(payload['p']))
            print(f"Tamaño de muestra requerido n = {n}")
        else:
            print("Acción no soportada por la IA extendida.")
            return

        if plot_flag:
            out_dir = ensure_images_dir()
            out_path = os.path.join(out_dir, f"{filename}.png")
            plt.savefig(out_path, dpi=200, bbox_inches='tight')
            print("Gráfico guardado en:", out_path)
            plt.show()
        else:
            plt.show(block=False)
    except Exception as e:
        print("Error resolviendo acción:", e)

# --------------- Menú Manual ---------------

def menu_manual():
    print("--- Modo Manual (Extendido) ---")
    print("4) Intervalo de confianza (media/proporción)")
    print("5) Prueba de hipótesis (media/proporción)")
    print("6) Percentil (inversa CDF)")
    print("7) Comparación de dos medias")
    print("8) Tamaño de muestra requerido")
    sel = input("Elige 4/5/6/7/8: ").strip()
    try:
        if sel == '4':
            kind = input("media (m) o proporción (p): ").strip().lower()
            conf = float(input("confianza (ej 0.95): ").strip())
            if kind == 'p':
                phat = float(input("phat (0-1): ").strip()); n = int(input("n: ").strip())
                low, high = ci_prop(phat, n, conf)
                print(f"IC proporción: ({low:.4f},{high:.4f})")
            else:
                mean = float(input("media muestral: ").strip()); sd=float(input("sd muestral: ").strip()); n=int(input("n: ").strip())
                use_t = n <= 30
                low, high = ci_mean(mean, sd, n, conf, use_t)
                print(f"IC media: ({low:.4f},{high:.4f})")
        elif sel == '5':
            kind = input("media (m) o proporción (p): ").strip().lower()
            tails = input("colas (left/right/two): ").strip().lower() or 'two'
            if kind == 'p':
                phat=float(input("phat: ").strip()); n=int(input("n: ").strip()); p0=float(input("p0: ").strip())
                stat, p = test_prop(phat, n, p0, tails)
                print(f"z = {stat:.4f}, p = {p:.5f}")
                plot_test_stat(stat, dist='z', tails=tails)
            else:
                mean=float(input("media muestral: ").strip()); sd=float(input("sd muestral: ").strip()); n=int(input("n: ").strip()); mu0=float(input("mu0: ").strip())
                use_t = n <= 30
                stat, p = test_mean(mean, sd, n, mu0, tails, use_t)
                print(f"{'t' if use_t else 'z'} = {stat:.4f}, p = {p:.5f}")
                plot_test_stat(stat, dist='t' if use_t else 'z', df=(n-1 if use_t else None), tails=tails)
        elif sel == '6':
            p=float(input("p (0-1): ").strip()); mu=float(input("mu: ").strip()); sigma=float(input("sigma>0: ").strip())
            x = percentile_inverse(p, mu, sigma)
            print(f"x = {x:.6f}")
        elif sel == '7':
            mean1=float(input("mean1: ").strip()); sd1=float(input("sd1: ").strip()); n1=int(input("n1: ").strip())
            mean2=float(input("mean2: ").strip()); sd2=float(input("sd2: ").strip()); n2=int(input("n2: ").strip())
            conf=float(input("confianza (0-1): ").strip()); eq=input("var iguales? (s/n): ").strip().lower()=='s'
            (low,high),(tstat,p)=compare_two_means(mean1,sd1,n1,mean2,sd2,n2,conf,eq)
            print(f"IC diff: ({low:.4f},{high:.4f})  |  t = {tstat:.4f}, p = {p:.5f}")
        elif sel == '8':
            target = input("para media (m) o proporción (p): ").strip().lower()
            margin=float(input("margen de error (>0): ").strip()); conf=float(input("confianza (0-1): ").strip())
            if target=='m':
                sigma=float(input("sigma estimada: ").strip())
                n=required_sample_size(margin, conf, sigma=sigma)
            else:
                p0=float(input("p estimada: ").strip())
                n=required_sample_size(margin, conf, p=p0)
            print("n requerido =", n)
        else:
            print("Opción no válida")
    except Exception as e:
        print("Error:", e)
    finally:
        # Guardar gráfico si existe
        if plt.get_fignums():
            if input("¿Guardar gráfico? (s/n): ").strip().lower()=='s':
                name = input("nombre archivo (sin extensión): ").strip() or 'resultado'
                out_dir = ensure_images_dir(); out = os.path.join(out_dir, f"{name}.png")
                plt.savefig(out, dpi=200, bbox_inches='tight'); print("Guardado en:", out)
            plt.show()

# --------------- App ---------------

def main():
    print("--- Calculadora Estadística Extendida ---")
    print("1) Manual normal (usar exel.py)")
    print("2) Manual extendido (IC/Test/Percentil/Comparación/Tamaño muestra)")
    print("3) IA (ChatGPT) extendida")
    sel = input("Elige 1/2/3: ").strip()
    if sel == '2':
        menu_manual()
    elif sel == '3':
        run_ai_mode_chatgpt_extended()
    else:
        print("Para el modo normal original usa: python exel.py")

if __name__ == '__main__':
    main()
