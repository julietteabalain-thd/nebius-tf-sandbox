# Tests d'infrastructure GPU Nebius

Procédure pour réaliser les tests soi-même depuis un terminal. Les commandes sont à copier une par une.

**Légende utilisée devant chaque commande**

| Pastille | Signification |
|---|---|
| ℹ️ INFO | Lecture seule, ne modifie rien, ne coûte rien. |
| ✏️ MODIFIE | Modifie le cluster, les pods ou ta machine locale. Pas de coût direct supplémentaire. |
| 💰 COÛT | Crée ou fait tourner des ressources facturées. |
| 🗑️ SUPPRIME | Supprime des ressources ou des données. |

Tous les répertoires sont relatifs à la racine du repository (`nebius-tf-sandbox/`).

---

# TEST 1 : communication entre deux Nodes GPU d'un cluster Kubernetes

## 1. Objectif

Mesurer et comprendre comment deux machines GPU B300 du même cluster communiquent, sans rien supposer :

1. Connectivité IP (ping) et latence.
2. Débit TCP (iperf3), avec 1 flux puis plusieurs flux en parallèle.
3. Interfaces réseau et mécanismes réellement disponibles (Ethernet/TCP, InfiniBand/RDMA, Cilium, OFED).
4. Vérification qu'un RDMA fonctionne réellement. Un paquet OFED installé ne prouve rien : seul un device visible plus un test de bande passante le prouve.
5. Communication GPU via NCCL (all_reduce), et transport réellement utilisé (`NET/Socket`, `NET/IB`...).

Ces trois niveaux sont distincts et ne se confondent pas :

| Niveau | Outil | Ce que ça mesure |
|---|---|---|
| Réseau entre Nodes (IP/TCP) | ping, iperf3 | Le chemin réseau pod → pod à travers le CNI. |
| RDMA | `ibv_devices`, `ib_write_bw` | Existence et usage d'un device RDMA. |
| GPU via NCCL | `torchrun` + `all_reduce` | La communication GPU → GPU, qui choisit elle-même son transport. |

## 2. Architecture

```
Node A (B300, 1 GPU)  ── Pod nettest-0 ─┐
                                         ├─ réseau pod (CNI/Cilium), pas hostNetwork
Node B (B300, 1 GPU)  ── Pod nettest-1 ─┘
Namespace "nettest", StatefulSet de 2 replicas, Service headless "nettest"
```

- Terraform crée le cluster et **2 Nodes** B300 (`-var node_count=2`).
- Un StatefulSet lance 2 pods avec l'image `nvcr.io/nvidia/pytorch:25.11-py3` (CUDA 13.0.2, comme le preset de driver `cuda13.0` des Nodes). L'anti-affinité impose un pod par Node.
- Le Service headless donne les noms DNS `nettest-0.nettest` et `nettest-1.nettest`. `torchrun` s'en sert comme adresse de rendez-vous.
- vLLM n'est **pas** déployé : il occuperait le GPU et ajouterait un disque facturé.

Fichiers utilisés :

| Fichier | Rôle |
|---|---|
| `k8s-cluster/tf/cluster/` | Cluster et Nodes (existant, non modifié). |
| `k8s-cluster/k8s/nettest/*.yaml` | Namespace, Service headless, StatefulSet. |
| `k8s-cluster/scripts/nettest-setup.sh` | Installe les outils réseau dans les pods. |
| `k8s-cluster/scripts/nettest-inventory.sh` | Inventaire en lecture seule. |
| `k8s-cluster/scripts/nettest-run.sh` | Ping, iperf3, RDMA, NCCL. |
| `k8s-cluster/scripts/nccl_allreduce.py` | Benchmark all_reduce PyTorch. |

## 3. Prérequis

- Outils : `terraform` (>= 1.5), `task`, `kubectl`, `jq`, CLI `nebius`.
- Un `.env` à la racine du repository, avec `NEBIUS_PROJECT_ID`, `NEBIUS_SUBNET_ID`, `NEBIUS_SA_ID`, `NEBIUS_SA_PUBLIC_KEY_ID` et `NEBIUS_SA_PRIVATE_KEY_FILE` (voir `.env.template`).
- `k8s-cluster/tf/cluster/terraform.tfvars` avec `allowed_cidrs` contenant ton IP publique en `/32`. Sans cela, l'API Kubernetes publique est inaccessible.
- **Quota B300 on-demand** : d'après le README, « Total NVIDIA B300 GPUs for regular VMs without reservations » est à 0 par défaut. Il en faut 2. Le quota « preemptible » est un autre quota.
- **Coût** (tarifs Nebius, novembre 2026) : B300 on-demand 9,50 $/GPU-heure, soit ≈ 19 $/h pour 2 Nodes, plus disque boot et IP publique. Une session de 2 h ≈ 40 $. En spot, c'est à partir de 0,99 $/GPU-heure, mais moins reproductible.

## 4. Commandes

Toutes se lancent depuis `k8s-cluster/` :

```bash
cd k8s-cluster
```

### 4.1 Vérifier l'authentification et le quota

ℹ️ INFO — Crée le profil du CLI `nebius` avec le compte de service du `.env`. Une seule fois. Écrit seulement dans la config locale du CLI, donc ✏️ MODIFIE (local).

```bash
task nebius:profile
```

ℹ️ INFO — Affiche les quotas du projet. Cherche la ligne B300 on-demand et vérifie qu'elle est >= 2.

```bash
nebius quotas quota-allowance list --parent-id "$NEBIUS_PROJECT_ID"
```

Si `NEBIUS_PROJECT_ID` n'est pas défini dans ton shell : `export $(grep NEBIUS_PROJECT_ID ../.env | tr -d '"')`.

### 4.2 Créer le cluster et les 2 Nodes

ℹ️ INFO — Initialise Terraform (télécharge le provider).

```bash
task tf:init
task tf:validate
```

ℹ️ INFO — Montre ce qui serait créé, sans rien créer. Vérifie : 1 cluster, 1 node group, `fixed_node_count = 2`, pas de `preemptible`/`follows_spot_price`.

```bash
task tf:plan -- -var node_count=2 
```

💰 COÛT — **Crée le cluster et les 2 Nodes B300 on-demand. La facturation démarre (~19 $/h).** Terraform demande confirmation (`yes`).

```bash
task tf:apply -- -var node_count=2 
```

Si cette commande échoue sur un quota ou une capacité, aller au dépannage.

✏️ MODIFIE (local) — Écrit `~/.kube/config` pour accéder au cluster.

```bash
task kubeconfig
```

ℹ️ INFO — Vérifie que les 2 Nodes sont `Ready`.

```bash
kubectl get nodes -o wide
```

ℹ️ INFO — Inventaire de ce que Nebius préinstalle : CNI (Cilium ?), plugin GPU, versions. À lire pour savoir ce que le cluster fournit, et ne rien supposer.

```bash
task cluster:report
```

### 4.3 Déployer les pods de test

✏️ MODIFIE — Crée le namespace, le Service et 2 pods avec 1 GPU chacun. Le premier pull de l'image fait ~20 Go.

```bash
task nettest:apply
task nettest:wait
task nettest:status
```

`nettest:wait` attend que les deux pods soient prêts (jusqu'à 30 min). `nettest:status` doit montrer `nettest-0` et `nettest-1` **sur deux Nodes différents** (colonne NODE).

✏️ MODIFIE (pods uniquement) — Installe `iperf3`, `ping`, les outils RDMA (`ibv_devices`, `perftest`) dans les pods et copie le script NCCL. Nécessite Internet sortant depuis les pods. À refaire si un pod est recréé.

```bash
task nettest:setup
```

### 4.4 Inventaire : versions, interfaces, RDMA

ℹ️ INFO — Lecture seule, dans les deux pods. Enregistre la sortie si tu veux la garder :

```bash
mkdir -p results && task nettest:inventory | tee results/inventory.txt
```

À regarder dans la sortie :

| Section | Ce qu'on cherche |
|---|---|
| `gpu, driver` | Version du driver (580 attendu avec `cuda13.0`). |
| `torch, cuda, nccl` | Versions réellement embarquées. `arch list` doit permettre le B300 (famille Blackwell, `sm_100`/`sm_103` ou PTX compatible). |
| `minimal GPU computation` | `matmul ok True`. Sinon l'image ne supporte pas le B300 (voir dépannage). |
| `network interfaces` | Interface du pod (souvent `eth0`) et son MTU. Pas d'interface IB attendue. |
| `RDMA: device files` | `/dev/infiniband` absent = aucun device RDMA visible dans le pod. |
| `RDMA: ibverbs devices` | Liste vide = pas de RDMA utilisable dans le pod. |
| `nvidia-smi topo -m` | Liens GPU–NIC. Avec 1 GPU par Node, il y a peu à voir. |

### 4.5 Mesures réseau et NCCL

Les mesures sont sauvegardées dans `k8s-cluster/results/nettest-<date>/` (ignoré par git).

✏️ MODIFIE (pods) / consomme du réseau et du GPU — Lance tout dans l'ordre (ping, iperf3, RDMA, NCCL). Compte 10 à 20 minutes.

```bash
task nettest:run
```

Ou étape par étape, pour comprendre chacune :

```bash
task nettest:run -- ping    # RTT entre les deux Nodes, 20 paquets
task nettest:run -- iperf   # débit TCP, 1/4/8/16 flux, puis sens inverse
task nettest:run -- rdma    # présence d'un device RDMA, puis ib_write_bw s'il existe
task nettest:run -- nccl    # all_reduce NCCL, trois configurations
```

Ce que fait chaque étape :

- **ping** : pod `nettest-0` vers l'IP du pod `nettest-1`, sur un autre Node. Il prouve la connectivité IP et donne la latence.
- **iperf3** : un serveur `iperf3 -s` dans `nettest-1`, un client dans `nettest-0` pendant 10 s. Un flux seul peut être limité (CPU, fenêtre TCP), d'où les essais à 4, 8 et 16 flux. Le dernier test inverse le sens.
- **rdma** : si `ibv_devices` ne liste rien, le script écrit que le RDMA est impossible dans ces pods et saute `ib_write_bw`. Sinon, il tente `ib_write_bw`.
- **nccl** : `torchrun` lancé sur les deux pods en même temps (1 processus, 1 GPU chacun), avec `NCCL_DEBUG=INFO`. Trois passes :
  1. `default` : NCCL choisit son transport.
  2. `ib-disabled` : `NCCL_IB_DISABLE=1`, force à ne pas utiliser l'IB.
  3. `ib-forced` : `NCCL_NET=IB`, force l'IB. Si ça échoue, c'est la preuve qu'aucun IB n'est utilisable. **Un échec ici est un résultat, pas un bug du test.**

Pour relire une sortie :

```bash
ls results/
cat results/nettest-*/40-nccl-default.txt
```

### 4.6 Option : `nccl-tests` (`all_reduce_perf`) plus standard

Pas inclus dans les scripts. `nccl-tests` multi-nodes a besoin de **MPI**, donc d'un moyen de lancer des processus d'un pod à l'autre. Cette variante est plus fragile que `torchrun`. **Elle n'a pas été testée.** À essayer seulement après les résultats ci-dessus.

✏️ MODIFIE (pods) — Compile `nccl-tests` avec MPI dans `nettest-0`, après `task nettest:setup` :

```bash
kubectl -n nettest exec nettest-0 -- sh -c '
  git clone --depth 1 https://github.com/NVIDIA/nccl-tests /tmp/nccl-tests &&
  cd /tmp/nccl-tests &&
  make -j MPI=1 MPI_HOME=$(dirname $(dirname $(which mpirun))) CUDA_HOME=/usr/local/cuda NCCL_HOME=/usr'
```

Le lancement sur 2 pods demande ensuite un accès SSH entre eux (`openssh-server`, clés, `mpirun -H nettest-0.nettest,nettest-1.nettest -np 2 --allow-run-as-root ./build/all_reduce_perf -b 8M -e 1G -f 2 -g 1`). Il faut la même compilation dans `nettest-1`. Si tu ne veux pas y passer du temps, le script `torchrun` donne les mêmes métriques (`algbw`, `busbw`).

## 5. Interpréter les résultats

| Mesure | Comment lire |
|---|---|
| ping | `0% packet loss` = connectivité OK. Le RTT moyen est la latence pod → pod entre Nodes. |
| iperf3 | Compare le `sender`/`receiver` en Gbit/s à 1 flux et à 16 flux. Si le débit augmente avec les flux, un flux seul est limité par le CPU ou TCP. Le plafond est la limite du réseau Ethernet. |
| inventaire RDMA | Pas de `/dev/infiniband` et pas de device `ibv_devices` : RDMA non disponible dans le pod. |
| NCCL (logs) | `NET/Socket` = NCCL passe par TCP. `NET/IB` = il passe par IB/RDMA. `No device found` ou `Using network Socket` pour IB confirme l'absence d'IB. |
| NCCL (`busbw`) | À comparer au résultat `iperf3` (en Gbit/s, colonne `busbw(Gbit/s)`). Avec `NET/Socket`, `busbw` se rapproche du débit TCP, très en dessous d'un fabric InfiniBand. |

Hypothèse probable, **à confirmer par tes mesures** : le node group n'a pas de fabric InfiniBand (preset 1 GPU), donc NCCL utilisera `NET/Socket` et `ib-forced` échouera.

## 6. Critères de réussite

- [ ] Les 2 Nodes sont `Ready` et les 2 pods sont sur des Nodes différents.
- [ ] `matmul ok True` dans l'inventaire : l'image supporte bien le B300.
- [ ] Ping sans perte et iperf3 donnent des débits mesurés.
- [ ] Les logs NCCL montrent clairement le transport choisi.
- [ ] `all_reduce` se termine avec `correctness OK`.
- [ ] Tu sais dire si RDMA est possible : device visible **et** `ib_write_bw` réussi, ou absence prouvée (`ib-forced` échoue, aucun device).

## 7. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `tf:apply` : quota insuffisant | Quota B300 on-demand à 0. | Demander une hausse à Nebius. En dernier recours, `-var preemptible=true` (spot, moins reproductible). |
| `tf:apply` : capacité indisponible | Pas de B300 libre dans la région. | Réessayer plus tard. |
| `kubectl` : timeout ou refus | Ton IP n'est pas dans `allowed_cidrs`. | Corriger `terraform.tfvars`, puis `task tf:apply -- -var node_count=2 -var preemptible=false` (sans changer les nodes). |
| Pods `Pending` | GPU non allouables, ou un seul Node. | `kubectl -n nettest describe pod nettest-0`, puis `kubectl get nodes` et `kubectl describe node <node>` (section Allocatable `nvidia.com/gpu`). |
| `ImagePullBackOff` | Pas d'accès à `nvcr.io` ou tag introuvable. | `kubectl -n nettest describe pod`. Essayer `25.10-py3` dans `k8s/nettest/statefulset.yaml`. |
| `matmul` échoue / `no kernel image` | L'image ne supporte pas le B300. | Remplacer le tag par un autre (`25.10-py3`), puis `task nettest:delete` et `task nettest:apply`. |
| `apt-get` échoue dans `nettest:setup` | Pas d'Internet sortant, ou un nom de paquet change. | Vérifier l'IP publique des Nodes (`node_public_ip = true`) ; lire l'erreur apt. |
| NCCL bloqué, puis timeout à 300 s | Les deux pods ne se joignent pas (DNS, port 29500) ou un seul a démarré. | `kubectl -n nettest exec nettest-0 -- getent hosts nettest-1.nettest`. Relancer l'étape. |
| Pod en `RunContainerError`, `IMEX channel 0 not found` | La variable `NVIDIA_IMEX_CHANNELS` est définie dans le pod : le runtime NVIDIA cherche un canal IMEX absent des Nodes. | Ne pas définir cette variable (absente du manifest actuel). Puis `task nettest:delete` et `task nettest:apply`. |
| `ib_write_bw` échoue alors qu'un device existe | Device RoCE : GID ou port à préciser. | Lire l'erreur de `results/.../30-rdma.txt` et ajouter `-x <gid_index>`. |
| Un Node a disparu (préemption) | Seulement en mode spot. | En on-demand, vérifier `kubectl get nodes` et les événements. |

## 8. Nettoyage

🗑️ SUPPRIME — Supprime les pods et le namespace. Les Nodes **continuent d'être facturés** :

```bash
task nettest:delete
```

🗑️ SUPPRIME — **Supprime le cluster et les 2 Nodes. Arrête la facturation.** Il faut repasser les mêmes variables que pour le `apply`.

```bash
task tf:destroy -- -var node_count=2 -var preemptible=false
```

ℹ️ INFO — Vérifie qu'il ne reste rien.

```bash
terraform -chdir=tf/cluster state list      # doit être vide
kubectl get nodes                           # doit échouer ou être vide
```

Vérifie aussi, avec le CLI `nebius`, qu'aucun disque ni IP publique orphelin ne reste (les ressources créées par Kubernetes sont hors état Terraform).

Les mesures locales restent dans `k8s-cluster/results/` (supprimables avec `rm -rf results/`, 🗑️ SUPPRIME).

**Ne laisse pas les Nodes allumés entre deux sessions : ~19 $/h.**
