//Arthur e João

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>

/* -------------------------------------------------------------------------- */
/* Utilitários para matrizes 2D alocadas dinamicamente                        */
/* -------------------------------------------------------------------------- */

/* Aloca uma matriz rows x cols inicializada com zeros */
static double **alloc_matrix(int rows, int cols) {
    double **m = (double **)malloc(rows * sizeof(double *));
    for (int i = 0; i < rows; i++) {
        m[i] = (double *)calloc(cols, sizeof(double));
    }
    return m;
}

/* Libera uma matriz */
static void free_matrix(double **m, int rows) {
    for (int i = 0; i < rows; i++) free(m[i]);
    free(m);
}

/* Lê uma imagem PGM e retorna a matriz de pixels */
double **read_pgm(const char *filename, int *rows, int *cols) {
    FILE *file = fopen(filename, "rb");
    if (!file) {
        printf("Erro: Nao foi possivel abrir o arquivo %s\n", filename);
        exit(1);
    }
    
    char magic[3];
    int max_val;
    
    // Lê o magic number
    if (fscanf(file, "%2s", magic) != 1) {
        printf("Erro: Arquivo PGM invalido (magic number)\n");
        fclose(file);
        exit(1);
    }
    
    // Ignora comentários
    int c;
    while ((c = fgetc(file)) == '#') {
        while ((c = fgetc(file)) != '\n');
    }
    ungetc(c, file);
    
    // Lê dimensões e valor máximo
    if (fscanf(file, "%d %d %d", cols, rows, &max_val) != 3) {
        printf("Erro: Arquivo PGM invalido (dimensoes)\n");
        fclose(file);
        exit(1);
    }
    
    fgetc(file); // Consome o whitespace após max_val
    
    // Aloca a matriz
    double **image = alloc_matrix(*rows, *cols);
    
    // Lê os pixels
    unsigned char pixel;
    for (int i = 0; i < *rows; i++) {
        for (int j = 0; j < *cols; j++) {
            if (fread(&pixel, 1, 1, file) != 1) {
                printf("Erro: Falha ao ler pixel [%d][%d]\n", i, j);
                fclose(file);
                exit(1);
            }
            image[i][j] = (double)pixel;
        }
    }
    
    fclose(file);
    printf("Imagem lida: %s (%dx%d)\n", filename, *cols, *rows);
    return image;
}

/* Escreve uma imagem em formato PGM */
void write_pgm(const char *filename, double **image, int rows, int cols) {
    FILE *file = fopen(filename, "wb");
    if (!file) {
        printf("Erro: Nao foi possivel criar o arquivo %s\n", filename);
        exit(1);
    }
    
    // Escreve header
    fprintf(file, "P5\n");
    fprintf(file, "%d %d\n", cols, rows);
    fprintf(file, "255\n");
    
    // Escreve pixels
    unsigned char pixel;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double val = image[i][j];
            // Clamp aos limites [0, 255]
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            pixel = (unsigned char)val;
            fwrite(&pixel, 1, 1, file);
        }
    }
    
    fclose(file);
    printf("Imagem salva: %s\n", filename);
}

/* -------------------------------------------------------------------------- */

// Função para criar o kernel gaussiano 2D
void create_gaussian_kernel(int size, double sigma, double** kernel) {
    if (size % 2 == 0) {
        printf("Erro: O tamanho do kernel deve ser ímpar.\n");
        exit(1);
    }
    
    int half = size / 2;
    double sum = 0.0;
    
    // Calcula o kernel gaussiano 2D e a soma para normalização
    for (int i = -half; i <= half; i++) {
        for (int j = -half; j <= half; j++) {
            kernel[i + half][j + half] = exp(-(i * i + j * j) / (2.0 * sigma * sigma));
            sum += kernel[i + half][j + half];
        }
    }
    
    // Normaliza para que a soma seja 1
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            kernel[i][j] /= sum;
        }
    }
}

// Função que aplica a convolução com padding (estratégia Python: cria matriz padded explícita)
void apply_convolution(double** image, int rows, int cols, double** kernel, int k_size, double** padded, double** output) {
    int pad = k_size / 2;
    
    /* Dimensões da imagem com padding */
    int pad_h = rows + 2 * pad;
    int pad_w = cols + 2 * pad;
    
    /* Aplica padding por replicação de bordas (mode='edge'), igual a np.pad */
    for (int i = 0; i < pad_h; i++) {
        for (int j = 0; j < pad_w; j++) {
            /* Clamp de índices para replicar borda */
            int si = i - pad;
            int sj = j - pad;
            if (si < 0)      si = 0;
            if (si >= rows) si = rows - 1;
            if (sj < 0)      sj = 0;
            if (sj >= cols) sj = cols - 1;
            padded[i][j] = image[si][sj];
        }
    }
    
    /* Aplica convolução sobre a matriz padded */
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double sum = 0.0;
            
            /* Multiplica elemento a elemento com o kernel e soma */
            for (int ki = 0; ki < k_size; ki++) {
                for (int kj = 0; kj < k_size; kj++) {
                    sum += padded[i + ki][j + kj] * kernel[ki][kj];
                }
            }
            output[i][j] = sum;
        }
    }
}

// Função para aplicar o blur de forma iterativa
void iterative_gaussian_blur(double** image, int rows, int cols, int k_size, int iterations, double sigma, double** final_out) {
    // Aloca a memória do kernel
    double** kernel = (double**)malloc(k_size * sizeof(double*));
    for (int i = 0; i < k_size; i++) {
        kernel[i] = (double*)malloc(k_size * sizeof(double));
    }
    
    // Cria o kernel uma vez
    create_gaussian_kernel(k_size, sigma, kernel);

    // Calcula dimensões do padding
    int pad = k_size / 2;
    int pad_h = rows + 2 * pad;
    int pad_w = cols + 2 * pad;

    // Aloca matrizes temporárias para as iterações
    double** current = (double**)malloc(rows * sizeof(double*));
    double** next = (double**)malloc(rows * sizeof(double*));
    double** padded = alloc_matrix(pad_h, pad_w);
    for (int i = 0; i < rows; i++) {
        current[i] = (double*)malloc(cols * sizeof(double));
        next[i] = (double*)malloc(cols * sizeof(double));
        for (int j = 0; j < cols; j++) {
            current[i][j] = image[i][j];
        }
    }

    // Aplica a convolução iterativamente[cite: 1]
    for (int iter = 0; iter < iterations; iter++) {
        apply_convolution(current, rows, cols, kernel, k_size, padded, next);
        
        // Atualiza a imagem atual com o resultado do desfoque da iteração
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                current[i][j] = next[i][j];
            }
        }
    }

    // Copia o resultado para a matriz final
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            final_out[i][j] = current[i][j];
        }
    }

    // Liberação de memória
    for (int i = 0; i < k_size; i++) free(kernel[i]);
    free(kernel);
    for (int i = 0; i < rows; i++) {
        free(current[i]);
        free(next[i]);
    }
    free(current);
    free(next);
    free_matrix(padded, pad_h);
}

int main(int argc, char *argv[]) {
    if (argc < 4) {
        printf("Uso: %s <caminho_imagem> <tamanho_label> <kernel_size>\n", argv[0]);
        return 1;
    }

    char *input_file = argv[1];
    char *img_label = argv[2]; // Ex: "512"
    int k_size = atoi(argv[3]);
    
    int iterations = 1000; // Mantenha igual ao teste paralelo
    double sigma = 1.0;
    int rows, cols;

    // Carregamento
    double **image = read_pgm(input_file, &rows, &cols);
    double **output = alloc_matrix(rows, cols);

    // Medição de tempo (usando omp_get_wtime para precisão total)
    double start = omp_get_wtime();
    iterative_gaussian_blur(image, rows, cols, k_size, iterations, sigma, output);
    double end = omp_get_wtime();

    // SAÍDA FORMATADA: Arquivo,Kernel,Threads,Tempo_s
    // Usamos '0' em threads para identificar o Serial no CSV
    printf("%s, %d, 0, %.4f\n", img_label, k_size, end - start);

    // Limpeza
    free_matrix(image, rows);
    free_matrix(output, rows);

    return 0;
}