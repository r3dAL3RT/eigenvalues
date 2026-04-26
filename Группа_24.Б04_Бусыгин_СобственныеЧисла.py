import math
import random
import copy


# НУЖНА абсолютная погрешность по всем методам 
# РЕАЛИЗОВАТЬ ПОНИЖЕНИЕ РАЗМЕРНОСТИ
# ------------------------------------------------------------
# Параметры (из задания)
# ------------------------------------------------------------
DELTA = 1e-8
RTOL = 1e-6
EPSILON = 1e-8
MAX_ITER = 1000
N_DIM = 6

# ------------------------------------------------------------
# Вспомогательные функции линейной алгебры 
# ------------------------------------------------------------

def zeros(n, m=None):
    if m is None:
        m = n
    return [[0.0 for _ in range(m)] for _ in range(n)]

def identity(n):
    m = zeros(n)
    for i in range(n):
        m[i][i] = 1.0
    return m

def copy_matrix(A):
    return [row[:] for row in A]

def vec_norm(v):
    return max(abs(x) for x in v)

def vec_normalize(v):
    n = vec_norm(v)
    if n > 1e-15:
        return [x / n for x in v]
    return v[:]

def mat_vec_mul(A, v):
    n = len(A)
    res = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(len(v)):
            s += A[i][j] * v[j]
        res[i] = s
    return res

def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    res = zeros(n, m)
    for i in range(n):
        for j in range(m):
            s = 0.0
            for p in range(k):
                s += A[i][p] * B[p][j]
            res[i][j] = s
    return res

def mat_sub(A, B):
    n = len(A)
    m = len(A[0])
    res = zeros(n, m)
    for i in range(n):
        for j in range(m):
            res[i][j] = A[i][j] - B[i][j]
    return res

def mat_add(A, B):
    n = len(A)
    m = len(A[0])
    res = zeros(n, m)
    for i in range(n):
        for j in range(m):
            res[i][j] = A[i][j] + B[i][j]
    return res

def mat_scale(A, s):
    n = len(A)
    m = len(A[0])
    res = zeros(n, m)
    for i in range(n):
        for j in range(m):
            res[i][j] = A[i][j] * s
    return res

def transpose(A):
    n = len(A)
    m = len(A[0])
    res = zeros(m, n)
    for i in range(n):
        for j in range(m):
            res[j][i] = A[i][j]
    return res

def outer(v, w):
    n = len(v)
    m = len(w)
    res = zeros(n, m)
    for i in range(n):
        for j in range(m):
            res[i][j] = v[i] * w[j]
    return res

def det(A):
    # Вычисление определителя методом Гаусса
    n = len(A)
    M = copy_matrix(A)
    det_val = 1.0
    for i in range(n):
        # Поиск ведущего элемента
        pivot = i
        for j in range(i + 1, n):
            if abs(M[j][i]) > abs(M[pivot][i]):
                pivot = j
        if abs(M[pivot][i]) < 1e-15:
            return 0.0
        if pivot != i:
            M[i], M[pivot] = M[pivot], M[i]
            det_val = -det_val
        det_val *= M[i][i]
        for j in range(i + 1, n):
            if abs(M[i][i]) > 1e-15:
                factor = M[j][i] / M[i][i]
                for k in range(i, n):
                    M[j][k] -= factor * M[i][k]
    return det_val

def inverse(A):
    # Обращение матрицы методом Гаусса-Жордана
    n = len(A)
    # Augmented matrix [A | I]
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    
    for i in range(n):
        pivot = i
        for j in range(i + 1, n):
            if abs(M[j][i]) > abs(M[pivot][i]):
                pivot = j
        if abs(M[pivot][i]) < 1e-15:
            raise ValueError("Matrix is singular")
        
        M[i], M[pivot] = M[pivot], M[i]
        
        divisor = M[i][i]
        for j in range(2 * n):
            M[i][j] /= divisor
            
        for j in range(n):
            if i != j:
                factor = M[j][i]
                for k in range(2 * n):
                    M[j][k] -= factor * M[i][k]
                    
    return [row[n:] for row in M]

def solve_linear_system(A, b):
    # Решение Ax = b методом Гаусса
    n = len(A)
    # Augmented matrix [A | b]
    M = [A[i][:] + [b[i]] for i in range(n)]
    
    for i in range(n):
        pivot = i
        for j in range(i + 1, n):
            if abs(M[j][i]) > abs(M[pivot][i]):
                pivot = j
        if abs(M[pivot][i]) < 1e-15:
            raise ValueError("System is singular")
        
        M[i], M[pivot] = M[pivot], M[i]
        
        divisor = M[i][i]
        for j in range(n + 1):
            M[i][j] /= divisor
            
        for j in range(n):
            if i != j:
                factor = M[j][i]
                for k in range(n + 1):
                    M[j][k] -= factor * M[i][k]
                    
    return [row[n] for row in M]

# ------------------------------------------------------------
# Генерация тестовой матрицы
# ------------------------------------------------------------
def generate_test_matrix(n, seed=42):
    random.seed(seed)
    # Генерация собственных чисел
    evals = sorted([random.uniform(-10, 10) for _ in range(n)], reverse=True)
    
    # Диагональная матрица Lambda
    Lambda = zeros(n)
    for i in range(n):
        Lambda[i][i] = evals[i]
        
    # Генерация матрицы C с проверкой на невырожденность
    C = None
    while True:
        C = [[random.uniform(-5, 5) for _ in range(n)] for _ in range(n)]
        # Добавляем диагональное преобладание для устойчивости
        for i in range(n):
            C[i][i] += n
            
        d = det(C)
        if abs(d) > EPSILON:
            break
            
    C_inv = inverse(C)
    
    # A = C^-1 * Lambda * C
    temp = mat_mul(C_inv, Lambda)
    A = mat_mul(temp, C)
    
    return A, Lambda, C

# ------------------------------------------------------------
# 1. Степенной метод
# ------------------------------------------------------------
def power_method(A, y0=None):
    n = len(A)
    if y0 is None:
        #Беру для простоты вектор из единиц
        z = [1 for _ in range(n)]
    else:
        z = y0[:]
    z = vec_normalize(z)
    
    lambda_prev = None
    lambda_k = 0.0
    
    for _ in range(MAX_ITER):
        y = mat_vec_mul(A, z)
        z_new = vec_normalize(y)
        
        # Вычисление собственного числа (отношение Релея упрощенное)
        idx = [i for i in range(n) if abs(z[i]) > DELTA]
        if not idx:
            idx = list(range(n))
            
        lambdas = []
        for i in idx:
            if abs(z[i]) > 1e-15:
                lambdas.append(y[i] / z[i])
        
        if lambdas:
            lambda_k = sum(lambdas) / len(lambdas)
        else:
            lambda_k = 0.0
            
        if lambda_prev is not None and abs(lambda_k - lambda_prev) <= RTOL * max(abs(lambda_k), abs(lambda_prev)):
            return lambda_k, z_new
            
        lambda_prev = lambda_k
        z = z_new
        
    return lambda_k, z

# ------------------------------------------------------------
# 2. Обратный степенной метод со сдвигами
# ------------------------------------------------------------
def inverse_power(A, sigma0, y0=None):
    n = len(A)
    if y0 is None:
        z = [1 for _ in range(n)]
    else:
        z = y0[:]
    z = vec_normalize(z)
    
    sigma = sigma0
    
    for _ in range(MAX_ITER):
        # shifted = A - sigma * I
        shifted = copy_matrix(A)
        for i in range(n):
            shifted[i][i] -= sigma
            
        try:
            y = solve_linear_system(shifted, z)
        except ValueError:
            return sigma, z
            
        z_new = vec_normalize(y)
        
        idx = [i for i in range(n) if abs(y[i]) > DELTA]
        if not idx:
            idx = list(range(n))
            
        mu = []
        for i in idx:
            if abs(y[i]) > 1e-10:
                mu.append(z[i] / y[i])
                
        if mu:
            sigma_new = sigma + sum(mu) / len(mu)
        else:
            sigma_new = sigma
            
        if abs(sigma_new - sigma) <= RTOL * max(abs(sigma_new), abs(sigma)):
            return sigma_new, z_new
            
        sigma = sigma_new
        z = z_new
        
    return sigma, z

# ------------------------------------------------------------
# 3. QR-алгоритм (с приведением к Хессенбергу)
# ------------------------------------------------------------
def hessenberg(A):
    n = len(A)
    H = copy_matrix(A)
    Q = identity(n)
    
    for k in range(n - 2):
        x = [H[i][k] for i in range(k + 1, n)]
        norm_x = vec_norm(x)
        
        if norm_x < 1e-15:
            continue
            
        sign = 1 if x[0] >= 0 else -1
        s = sign * norm_x
        
        v = [0.0] * n
        v[k + 1] = x[0] - s
        for i in range(1, len(x)):
            v[k + 1 + i] = x[i]
            
        denom = 2 * s * (s - x[0])
        mu = 1 / math.sqrt(denom) if denom > 0 else 0
        
        v = [val * mu for val in v]
        
        # Применение отражения слева: H = (I - 2vv^T)H
        # H[k+1:, :] -= 2 * outer(v[k+1:], v @ H)
        # Упрощенная реализация через циклы для наглядности
        v_part = v[k+1:]
        
        # Вычисление v^T * H для строк k+1..n
        # vtH = [sum(v_part[i-(k+1)] * H[i][j] for i in range(k+1, n)) for j in range(n)]
        vtH = [0.0] * n
        for j in range(n):
            s_sum = 0.0
            for i in range(k+1, n):
                s_sum += v[i] * H[i][j]
            vtH[j] = s_sum
            
        for i in range(k+1, n):
            for j in range(n):
                H[i][j] -= 2 * v[i] * vtH[j]
                
        # H = H(I - 2vv^T)
        # H[:, k+1:] -= 2 * outer(H @ v, v[k+1:])
        # Hv = H @ v
        Hv = [0.0] * n
        for i in range(n):
            s_sum = 0.0
            for j in range(k+1, n):
                s_sum += H[i][j] * v[j]
            Hv[i] = s_sum
            
        for i in range(n):
            for j in range(k+1, n):
                H[i][j] -= 2 * Hv[i] * v[j]
                
        # Накопление Q
        # Q[:, k+1:] -= 2 * outer(Q @ v, v[k+1:])
        Qv = [0.0] * n
        for i in range(n):
            s_sum = 0.0
            for j in range(k+1, n):
                s_sum += Q[i][j] * v[j]
            Qv[i] = s_sum
            
        for i in range(n):
            for j in range(k+1, n):
                Q[i][j] -= 2 * Qv[i] * v[j]
                
    return H, Q

def qr_algorithm(A):
    H, _ = hessenberg(A)
    n = len(H)
    eigenvalues = []
    m = n
    
    while m > 1:
        if abs(H[m-1][m-2]) < EPSILON:
            eigenvalues.append(H[m-1][m-1])
            # понижение размерности
            m -= 1
            continue
            
        mu = H[m-1][m-1]
        
        # Сдвиг
        for i in range(m):
            H[i][i] -= mu
            
        # QR-разложение вращениями Гивенса
        for k in range(m - 1):
            x = H[k][k]
            y = H[k+1][k]
            r = math.hypot(x, y)
            c = x / r if r != 0 else 1
            s = -y / r if r != 0 else 0
            
            # Применяем вращение слева к строкам k и k+1
            for j in range(k, m):
                a = H[k][j]
                b = H[k+1][j]
                H[k][j] = c * a - s * b
                H[k+1][j] = s * a + c * b
                
            # Применяем вращение справа к столбцам k и k+1
            for i in range(m):
                a = H[i][k]
                b = H[i][k+1]
                H[i][k] = c * a - s * b
                H[i][k+1] = s * a + c * b
                
        # Обратный сдвиг
        for i in range(m):
            H[i][i] += mu
            
    eigenvalues.append(H[0][0])
    return sorted(eigenvalues, reverse=True)

# ------------------------------------------------------------
# Основная программа
# ------------------------------------------------------------
def main():
    print("Генерация тестовой матрицы...")
    A, Lambda_true, _ = generate_test_matrix(N_DIM)
    true_evals = sorted([Lambda_true[i][i] for i in range(N_DIM)], reverse=True)

    print("\n--- Степенной метод ---")
    lam_max, vec_max = power_method(A)
    print(f"Наибольшее λ = {lam_max:.10f}")
    abs_err_power = abs(lam_max - true_evals[0])
    print(f"Абсолютная погрешность (максимальное) = {abs_err_power:.2e}")

    print("\n--- Обратный степенной метод со сдвигами ---")
    random.seed(123)
    shifts = [lam_max] + [random.uniform(-10, 10) for _ in range(N_DIM-1)]
    eigenpairs = []
    for s in shifts:
        v0 = [random.uniform(-1, 1) for _ in range(N_DIM)]
        for _, vf in eigenpairs:
            dot = sum(v0[i] * vf[i] for i in range(N_DIM))
            v0 = [v0[i] - dot * vf[i] for i in range(N_DIM)]
        v0 = vec_normalize(v0)
        ev, vec = inverse_power(A, s, v0)
        eigenpairs.append((ev, vec))
    print("Найденные собственные числа: ")
    found_evals = []
    for ev, _ in eigenpairs:
        print(f"  {ev:.10f}")
        found_evals.append(ev)
    # Сортируем найденные числа по убыванию и сравниваем с истинными
    found_evals_sorted = sorted(found_evals, reverse=True)
    abs_err_inv = [abs(found_evals_sorted[i] - true_evals[i]) for i in range(N_DIM)]
    print("Абсолютные погрешности (обратный степенной):")
    for i, err in enumerate(abs_err_inv):
        print(f"  λ_{i+1}: {err:.2e}")

    print("\n--- QR-алгоритм ---")
    evals_qr = qr_algorithm(A)
    print("Собственные числа (QR): ", [f"{x:.10f}" for x in evals_qr])
    abs_err_qr = [abs(evals_qr[i] - true_evals[i]) for i in range(N_DIM)]
    print("Абсолютные погрешности (QR):")
    for i, err in enumerate(abs_err_qr):
        print(f"  λ_{i+1}: {err:.2e}")

    print("\n--- Истинные собственные числа ---")
    print([f"{x:.10f}" for x in true_evals])

if __name__ == "__main__":
    main()
