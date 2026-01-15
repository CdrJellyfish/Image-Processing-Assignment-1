# ga_optimizer.py
import random
import numpy as np
from multiprocessing import Pool, cpu_count
from config import OP_NAMES
from utils import random_params, clamp_params, evaluate_wrapper, get_pipeline_metrics

def random_pipeline(min_len=4, max_len=7):
    """Generates a random pipeline of operations."""
    L = random.randint(min_len, max_len)
    pipeline = []
    for _ in range(L):
        name = random.choice(OP_NAMES)
        pipeline.append({"name": name, "params": random_params(name)})
    return pipeline

def mutate_pipeline(p, rate=0.2, min_len=4, max_len=7):
    """Mutates a pipeline by altering, adding, removing, or swapping operations."""
    q = [{"name": op["name"], "params": dict(op.get("params", {}))} for op in p]
    # Add or remove an operation
    if random.random() < rate:
        if len(q) < max_len and (len(q) <= min_len or random.random() < 0.5):
            name = random.choice(OP_NAMES)
            q.insert(random.randrange(0, len(q) + 1), {"name": name, "params": random_params(name)})
        elif len(q) > min_len:
            del q[random.randrange(len(q))]
    # Mutate existing operations
    for i in range(len(q)):
        if random.random() < rate:
            if random.random() < 0.5:  # Replace operation
                name = random.choice(OP_NAMES)
                q[i] = {"name": name, "params": random_params(name)}
            else:  # Jitter parameters
                name = q[i]["name"]
                params = q[i].get("params", {})
                for k in list(params.keys()):
                    if random.random() < 0.7:
                        jitter = np.random.normal(0, 0.2) if isinstance(params[k], float) else np.random.randint(-2, 3)
                        params[k] = params[k] + jitter
                q[i]["params"] = clamp_params(name, params)
    # Swap operations
    if len(q) >= 2 and random.random() < rate:
        i, j = random.sample(range(len(q)), 2)
        q[i], q[j] = q[j], q[i]
    return q

def crossover(p1, p2):
    """Performs a single-point crossover between two parent pipelines."""
    if not p1 or not p2: return p1, p2
    i = random.randrange(len(p1))
    j = random.randrange(len(p2))
    return p1[:i] + p2[j:], p2[:j] + p1[i:]

def ga_optimize(pairs, generations=20, pop_size=30, objective="ssim", elitism=2,
                mutation_rate=0.2, crossover_prob=0.8, tournament_size=3,
                min_len=4, max_len=7, weights=None, consistency_penalty=0.0,
                batch_size=0, improvement_factor=0.0, verbose=True):
    """Optimizes an image enhancement pipeline using a Genetic Algorithm."""
    population = [random_pipeline(min_len, max_len) for _ in range(pop_size)]
    effective_batch_size = batch_size if 0 < batch_size < len(pairs) else len(pairs)
    
    with Pool(processes=cpu_count()) as pool:
        for gen in range(generations):
            random.shuffle(pairs)
            current_batch = pairs[:effective_batch_size]
            eval_args = [(ind, current_batch, objective, weights, consistency_penalty, improvement_factor) for ind in population]
            fitnesses = pool.map(evaluate_wrapper, eval_args)
        
            def tournament(k=3):
                cand = random.sample(range(pop_size), k)
                cand.sort(key=lambda idx: fitnesses[idx], reverse=True)
                return population[cand[0]]
            
            new_pop = []
            elite_idx = np.argsort(fitnesses)[-elitism:][::-1]
            for idx in elite_idx:
                new_pop.append(population[idx])
            
            while len(new_pop) < pop_size:
                p1, p2 = tournament(k=tournament_size), tournament(k=tournament_size)
                if random.random() < crossover_prob:
                    c1, c2 = crossover(p1, p2)
                else:
                    c1, c2 = p1, p2
                new_pop.extend([mutate_pipeline(c1, rate=mutation_rate), mutate_pipeline(c2, rate=mutation_rate)])

            population = new_pop[:pop_size]
            
            if verbose:
                print(f"[GA] Gen {gen+1}/{generations} best (on batch)={max(fitnesses):.4f}")

        final_eval_args = [(ind, pairs, objective, weights, consistency_penalty, improvement_factor) for ind in population]
        final_fitnesses = pool.map(evaluate_wrapper, final_eval_args)

    best_idx = int(np.argmax(final_fitnesses))
    best_pipeline = population[best_idx]
    best_score = float(final_fitnesses[best_idx])
    detailed_metrics = get_pipeline_metrics(best_pipeline, pairs)
    return best_pipeline, best_score, detailed_metrics