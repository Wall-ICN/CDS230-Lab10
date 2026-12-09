{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "72bd1b34-cfea-43e7-954c-ea7cf4c483db",
   "metadata": {},
   "source": [
    "# Electrical Grid Stability Prediction with Deep Learning\n",
    "CDS 230 LAB 10\n",
    "\n",
    "Dae yeong Mun, Will Roberts"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "d4b76cba-2528-460b-b20f-6c5297689329",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>tau1</th>\n",
       "      <th>tau2</th>\n",
       "      <th>tau3</th>\n",
       "      <th>tau4</th>\n",
       "      <th>p1</th>\n",
       "      <th>p2</th>\n",
       "      <th>p3</th>\n",
       "      <th>p4</th>\n",
       "      <th>g1</th>\n",
       "      <th>g2</th>\n",
       "      <th>g3</th>\n",
       "      <th>g4</th>\n",
       "      <th>stab</th>\n",
       "      <th>stabf</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>2.959060</td>\n",
       "      <td>3.079885</td>\n",
       "      <td>8.381025</td>\n",
       "      <td>9.780754</td>\n",
       "      <td>3.763085</td>\n",
       "      <td>-0.782604</td>\n",
       "      <td>-1.257395</td>\n",
       "      <td>-1.723086</td>\n",
       "      <td>0.650456</td>\n",
       "      <td>0.859578</td>\n",
       "      <td>0.887445</td>\n",
       "      <td>0.958034</td>\n",
       "      <td>0.055347</td>\n",
       "      <td>unstable</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>9.304097</td>\n",
       "      <td>4.902524</td>\n",
       "      <td>3.047541</td>\n",
       "      <td>1.369357</td>\n",
       "      <td>5.067812</td>\n",
       "      <td>-1.940058</td>\n",
       "      <td>-1.872742</td>\n",
       "      <td>-1.255012</td>\n",
       "      <td>0.413441</td>\n",
       "      <td>0.862414</td>\n",
       "      <td>0.562139</td>\n",
       "      <td>0.781760</td>\n",
       "      <td>-0.005957</td>\n",
       "      <td>stable</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>8.971707</td>\n",
       "      <td>8.848428</td>\n",
       "      <td>3.046479</td>\n",
       "      <td>1.214518</td>\n",
       "      <td>3.405158</td>\n",
       "      <td>-1.207456</td>\n",
       "      <td>-1.277210</td>\n",
       "      <td>-0.920492</td>\n",
       "      <td>0.163041</td>\n",
       "      <td>0.766689</td>\n",
       "      <td>0.839444</td>\n",
       "      <td>0.109853</td>\n",
       "      <td>0.003471</td>\n",
       "      <td>unstable</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>0.716415</td>\n",
       "      <td>7.669600</td>\n",
       "      <td>4.486641</td>\n",
       "      <td>2.340563</td>\n",
       "      <td>3.963791</td>\n",
       "      <td>-1.027473</td>\n",
       "      <td>-1.938944</td>\n",
       "      <td>-0.997374</td>\n",
       "      <td>0.446209</td>\n",
       "      <td>0.976744</td>\n",
       "      <td>0.929381</td>\n",
       "      <td>0.362718</td>\n",
       "      <td>0.028871</td>\n",
       "      <td>unstable</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>3.134112</td>\n",
       "      <td>7.608772</td>\n",
       "      <td>4.943759</td>\n",
       "      <td>9.857573</td>\n",
       "      <td>3.525811</td>\n",
       "      <td>-1.125531</td>\n",
       "      <td>-1.845975</td>\n",
       "      <td>-0.554305</td>\n",
       "      <td>0.797110</td>\n",
       "      <td>0.455450</td>\n",
       "      <td>0.656947</td>\n",
       "      <td>0.820923</td>\n",
       "      <td>0.049860</td>\n",
       "      <td>unstable</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "       tau1      tau2      tau3      tau4        p1        p2        p3  \\\n",
       "0  2.959060  3.079885  8.381025  9.780754  3.763085 -0.782604 -1.257395   \n",
       "1  9.304097  4.902524  3.047541  1.369357  5.067812 -1.940058 -1.872742   \n",
       "2  8.971707  8.848428  3.046479  1.214518  3.405158 -1.207456 -1.277210   \n",
       "3  0.716415  7.669600  4.486641  2.340563  3.963791 -1.027473 -1.938944   \n",
       "4  3.134112  7.608772  4.943759  9.857573  3.525811 -1.125531 -1.845975   \n",
       "\n",
       "         p4        g1        g2        g3        g4      stab     stabf  \n",
       "0 -1.723086  0.650456  0.859578  0.887445  0.958034  0.055347  unstable  \n",
       "1 -1.255012  0.413441  0.862414  0.562139  0.781760 -0.005957    stable  \n",
       "2 -0.920492  0.163041  0.766689  0.839444  0.109853  0.003471  unstable  \n",
       "3 -0.997374  0.446209  0.976744  0.929381  0.362718  0.028871  unstable  \n",
       "4 -0.554305  0.797110  0.455450  0.656947  0.820923  0.049860  unstable  "
      ]
     },
     "execution_count": 1,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "df = pd.read_csv('Data_for_UCI_named.csv')\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "fd4d04cb-f7fb-4923-b9e1-83a8fef78f4f",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Number of observations: 10000\n",
      "Number of columns: 14\n",
      "<class 'pandas.DataFrame'>\n",
      "RangeIndex: 10000 entries, 0 to 9999\n",
      "Data columns (total 14 columns):\n",
      " #   Column  Non-Null Count  Dtype  \n",
      "---  ------  --------------  -----  \n",
      " 0   tau1    10000 non-null  float64\n",
      " 1   tau2    10000 non-null  float64\n",
      " 2   tau3    10000 non-null  float64\n",
      " 3   tau4    10000 non-null  float64\n",
      " 4   p1      10000 non-null  float64\n",
      " 5   p2      10000 non-null  float64\n",
      " 6   p3      10000 non-null  float64\n",
      " 7   p4      10000 non-null  float64\n",
      " 8   g1      10000 non-null  float64\n",
      " 9   g2      10000 non-null  float64\n",
      " 10  g3      10000 non-null  float64\n",
      " 11  g4      10000 non-null  float64\n",
      " 12  stab    10000 non-null  float64\n",
      " 13  stabf   10000 non-null  str    \n",
      "dtypes: float64(13), str(1)\n",
      "memory usage: 1.1 MB\n"
     ]
    }
   ],
   "source": [
    "print(\"Number of observations:\", df.shape[0])\n",
    "print(\"Number of columns:\", df.shape[1])\n",
    "\n",
    "df.info()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "47a772a6-6190-4046-9e0c-2be94fbcff8a",
   "metadata": {},
   "source": [
    "# Data Preparation (Data or Feature Engineering)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "a99aaefa-9f4d-46e0-be2e-e287f0c1aa78",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "tau1     0\n",
      "tau2     0\n",
      "tau3     0\n",
      "tau4     0\n",
      "p1       0\n",
      "p2       0\n",
      "p3       0\n",
      "p4       0\n",
      "g1       0\n",
      "g2       0\n",
      "g3       0\n",
      "g4       0\n",
      "stab     0\n",
      "stabf    0\n",
      "dtype: int64\n",
      "Duplicate rows: 0\n"
     ]
    }
   ],
   "source": [
    "print(df.isnull().sum())\n",
    "print(\"Duplicate rows:\", df.duplicated().sum())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "85c2012d-29f1-4b66-8854-d07eb273c2ac",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>tau1</th>\n",
       "      <th>tau2</th>\n",
       "      <th>tau3</th>\n",
       "      <th>tau4</th>\n",
       "      <th>p1</th>\n",
       "      <th>p2</th>\n",
       "      <th>p3</th>\n",
       "      <th>p4</th>\n",
       "      <th>g1</th>\n",
       "      <th>g2</th>\n",
       "      <th>g3</th>\n",
       "      <th>g4</th>\n",
       "      <th>stab</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>count</th>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "      <td>10000.000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>mean</th>\n",
       "      <td>5.250</td>\n",
       "      <td>5.250</td>\n",
       "      <td>5.250</td>\n",
       "      <td>5.250</td>\n",
       "      <td>3.750</td>\n",
       "      <td>-1.250</td>\n",
       "      <td>-1.250</td>\n",
       "      <td>-1.250</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.016</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>std</th>\n",
       "      <td>2.743</td>\n",
       "      <td>2.743</td>\n",
       "      <td>2.743</td>\n",
       "      <td>2.743</td>\n",
       "      <td>0.752</td>\n",
       "      <td>0.433</td>\n",
       "      <td>0.433</td>\n",
       "      <td>0.433</td>\n",
       "      <td>0.274</td>\n",
       "      <td>0.274</td>\n",
       "      <td>0.274</td>\n",
       "      <td>0.274</td>\n",
       "      <td>0.037</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>min</th>\n",
       "      <td>0.501</td>\n",
       "      <td>0.500</td>\n",
       "      <td>0.501</td>\n",
       "      <td>0.500</td>\n",
       "      <td>1.583</td>\n",
       "      <td>-2.000</td>\n",
       "      <td>-2.000</td>\n",
       "      <td>-2.000</td>\n",
       "      <td>0.050</td>\n",
       "      <td>0.050</td>\n",
       "      <td>0.050</td>\n",
       "      <td>0.050</td>\n",
       "      <td>-0.081</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>25%</th>\n",
       "      <td>2.875</td>\n",
       "      <td>2.875</td>\n",
       "      <td>2.876</td>\n",
       "      <td>2.875</td>\n",
       "      <td>3.218</td>\n",
       "      <td>-1.625</td>\n",
       "      <td>-1.625</td>\n",
       "      <td>-1.625</td>\n",
       "      <td>0.288</td>\n",
       "      <td>0.288</td>\n",
       "      <td>0.288</td>\n",
       "      <td>0.287</td>\n",
       "      <td>-0.016</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>50%</th>\n",
       "      <td>5.250</td>\n",
       "      <td>5.250</td>\n",
       "      <td>5.250</td>\n",
       "      <td>5.250</td>\n",
       "      <td>3.751</td>\n",
       "      <td>-1.250</td>\n",
       "      <td>-1.250</td>\n",
       "      <td>-1.250</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.525</td>\n",
       "      <td>0.017</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>75%</th>\n",
       "      <td>7.625</td>\n",
       "      <td>7.625</td>\n",
       "      <td>7.625</td>\n",
       "      <td>7.625</td>\n",
       "      <td>4.282</td>\n",
       "      <td>-0.875</td>\n",
       "      <td>-0.875</td>\n",
       "      <td>-0.875</td>\n",
       "      <td>0.762</td>\n",
       "      <td>0.762</td>\n",
       "      <td>0.762</td>\n",
       "      <td>0.762</td>\n",
       "      <td>0.045</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>max</th>\n",
       "      <td>9.999</td>\n",
       "      <td>10.000</td>\n",
       "      <td>9.999</td>\n",
       "      <td>9.999</td>\n",
       "      <td>5.864</td>\n",
       "      <td>-0.500</td>\n",
       "      <td>-0.500</td>\n",
       "      <td>-0.500</td>\n",
       "      <td>1.000</td>\n",
       "      <td>1.000</td>\n",
       "      <td>1.000</td>\n",
       "      <td>1.000</td>\n",
       "      <td>0.109</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "            tau1       tau2       tau3       tau4         p1         p2  \\\n",
       "count  10000.000  10000.000  10000.000  10000.000  10000.000  10000.000   \n",
       "mean       5.250      5.250      5.250      5.250      3.750     -1.250   \n",
       "std        2.743      2.743      2.743      2.743      0.752      0.433   \n",
       "min        0.501      0.500      0.501      0.500      1.583     -2.000   \n",
       "25%        2.875      2.875      2.876      2.875      3.218     -1.625   \n",
       "50%        5.250      5.250      5.250      5.250      3.751     -1.250   \n",
       "75%        7.625      7.625      7.625      7.625      4.282     -0.875   \n",
       "max        9.999     10.000      9.999      9.999      5.864     -0.500   \n",
       "\n",
       "              p3         p4         g1         g2         g3         g4  \\\n",
       "count  10000.000  10000.000  10000.000  10000.000  10000.000  10000.000   \n",
       "mean      -1.250     -1.250      0.525      0.525      0.525      0.525   \n",
       "std        0.433      0.433      0.274      0.274      0.274      0.274   \n",
       "min       -2.000     -2.000      0.050      0.050      0.050      0.050   \n",
       "25%       -1.625     -1.625      0.288      0.288      0.288      0.287   \n",
       "50%       -1.250     -1.250      0.525      0.525      0.525      0.525   \n",
       "75%       -0.875     -0.875      0.762      0.762      0.762      0.762   \n",
       "max       -0.500     -0.500      1.000      1.000      1.000      1.000   \n",
       "\n",
       "            stab  \n",
       "count  10000.000  \n",
       "mean       0.016  \n",
       "std        0.037  \n",
       "min       -0.081  \n",
       "25%       -0.016  \n",
       "50%        0.017  \n",
       "75%        0.045  \n",
       "max        0.109  "
      ]
     },
     "execution_count": 4,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "df.describe().round(3)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "81797f9e-cfa5-4562-aeb4-87711ea28d08",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "tau1: 0\n",
      "tau2: 0\n",
      "tau3: 0\n",
      "tau4: 0\n",
      "p1: 0\n",
      "p2: 0\n",
      "p3: 0\n",
      "p4: 0\n",
      "g1: 0\n",
      "g2: 0\n",
      "g3: 0\n",
      "g4: 0\n",
      "stab: 0\n"
     ]
    }
   ],
   "source": [
    "# Check zero values in numerical columns\n",
    "\n",
    "for col in df.select_dtypes(include=np.number).columns:\n",
    "    print(col + \": \" + str((df[col] == 0).sum()))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "ecb22754-85e8-4e7c-b967-65aa73726dda",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "stabf\n",
      "unstable    6380\n",
      "stable      3620\n",
      "Name: count, dtype: int64\n"
     ]
    },
    {
     "data": {
      "image/png": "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llE4cOCAnD9/XmrWrOlMhetkyqpVq0psbKw54WG1atUke3b3l7nu1/8s9XQtutq5ddLgo0ePmpP+6tINqlatWuZUAHpf1mqoVapUkdy5c3vsoz629kmXktclH7JlS7tkT4Mw/R09nUiJEiWu4QgBgY/3LjIaQRGyhBEjRkjlypVl+vTpzn1vvvmm/P777xIZGelcoFMDIz3Jr54EWM9tp+tTff/9986T+M6dO9ecz658+fLmA1aDok8++URWrlxpFvTU4bNRo0aZtvpYGozNmTPHXNfz3ukQ2BtvvCGPPvqoW/9iYmLMKWN0GO348eNSsmRJ+eabb1I8efC///4rgwYNks8++0wqVapkAq8777xT5s+f79VS9ECw4b2L60LXKQL83QMPPJD41FNPue175plnElu2bOm8/uijjyZmz5498YcffjDXL168mFi/fv3EJ554wlxPSEhIDA0NTfz888+dv/PTTz8lbtmyxVzu379/YseOHVPtR2RkZGKePHkSDx8+7Pa4+lb65JNPzPULFy4kNmvWLLF9+/bONoMGDUps166d8/qIESMSGzVqlBgXF2eunz9/PrF58+aJAwcO9PEIAYGL9y6uFzJFCCh33323NG3a1LlibatWrWTt2rXm+tWrV+XKlSsmS2Np3Lhxmvepv6NDXJoByps3r+TPn99klTp06OBso8NlDz30kLmsw3xjxoyRe++91wzHJc38aD/efvttGT58uERHR5thN9203++9955txwIIFLx3cb0QFCGgFC9e3O16aGioXLhwwVzOkSOHGfoaMGCATJ482QRQXbt2lYYNG6Z4fxpQ6ewyHZLToTANtLRmSOuPXGntkqfrOqx26623ut2mp5nRYOnzzz83Q2yuOPUMkBzvXVwvBEXIEkJCQkw2xZVrxsdb/fr1k0ceeUQ2bNhgAhINjGbOnCmPPfaYx/a9e/c29UMvvvii6YMKCwsz/7m60vokVxo4Ka1pSkozSUrPq9a+fft0PwcgGPHexfXAitbIEjQQOXTokNu+zZs3p+s+NIjSTbM9Ggy98sor0qlTJ1mxYoUzWNFCa9dhM52VFh4e7gyIduzYYTI9SW3cuNEZCCkt3C5WrJiUK1cuWdtChQpJnTp1PK5rlDS4AsB7F9cPmSJkCVq/065dOzMjTIemdNbWb7/95qwf8obORmvevLn5j1On2+tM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",
      "text/plain": [
       "<Figure size 640x480 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "print(df['stabf'].value_counts())\n",
    "\n",
    "df['stabf'].value_counts().plot(\n",
    "    kind='bar',\n",
    "    color=['steelblue', 'orange'],\n",
    "    edgecolor='black'\n",
    ")\n",
    "\n",
    "plt.title('Electrical Grid Stability Distribution')\n",
    "plt.xlabel('Grid Stability')\n",
    "plt.ylabel('Number of Observations')\n",
    "plt.xticks(rotation=0)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "b14c2c4b-5854-48c9-9d05-1d3448668de8",
   "metadata": {},
   "source": [
    "The dataset contains 10,000 observations with no missing\n",
    "values or duplicate rows. About 63.8% of the observations\n",
    "are unstable, while 36.2% are stable. Since the classes\n",
    "are not evenly distributed, accuracy alone may not be\n",
    "enough to evaluate the model."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "51e6cacb-001a-4753-9623-635637a2538f",
   "metadata": {},
   "source": [
    " # Feature Engineering"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "2352150c-d419-4a5e-b1e7-dfe3ed42be0a",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "       tau1      tau2      tau3      tau4        p1        p2        p3  \\\n",
      "0  2.959060  3.079885  8.381025  9.780754  3.763085 -0.782604 -1.257395   \n",
      "1  9.304097  4.902524  3.047541  1.369357  5.067812 -1.940058 -1.872742   \n",
      "2  8.971707  8.848428  3.046479  1.214518  3.405158 -1.207456 -1.277210   \n",
      "3  0.716415  7.669600  4.486641  2.340563  3.963791 -1.027473 -1.938944   \n",
      "4  3.134112  7.608772  4.943759  9.857573  3.525811 -1.125531 -1.845975   \n",
      "\n",
      "         p4        g1        g2        g3        g4  \n",
      "0 -1.723086  0.650456  0.859578  0.887445  0.958034  \n",
      "1 -1.255012  0.413441  0.862414  0.562139  0.781760  \n",
      "2 -0.920492  0.163041  0.766689  0.839444  0.109853  \n",
      "3 -0.997374  0.446209  0.976744  0.929381  0.362718  \n",
      "4 -0.554305  0.797110  0.455450  0.656947  0.820923  \n",
      "0    0\n",
      "1    1\n",
      "2    0\n",
      "3    0\n",
      "4    0\n",
      "Name: stabf, dtype: int64\n",
      "Input dimensions: (10000, 12)\n"
     ]
    }
   ],
   "source": [
    "# Remove the stability score to prevent data leakage\n",
    "\n",
    "X = df.drop(columns=['stab', 'stabf'])\n",
    "\n",
    "# Convert the target variable into numerical values\n",
    "\n",
    "y = df['stabf'].map({'stable': 1, 'unstable': 0})\n",
    "\n",
    "print(X.head())\n",
    "print(y.head())\n",
    "print(\"Input dimensions:\", X.shape)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "95d63c60-3edc-49a9-a34d-f51fd2905290",
   "metadata": {},
   "source": [
    "# Splitting the Dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "1a0a026f-9fca-4b28-b849-94a16922698b",
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.model_selection import train_test_split\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.2, random_state=42, stratify=y\n",
    ")\n",
    "\n",
    "X_train, X_val, y_train, y_val = train_test_split(\n",
    "    X_train, y_train, test_size=0.2,\n",
    "    random_state=42, stratify=y_train\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "24102729-1fd3-4e87-a735-b1697adf3558",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Training data: (6400, 12)\n",
      "Validation data: (1600, 12)\n",
      "Testing data: (2000, 12)\n"
     ]
    }
   ],
   "source": [
    "print(\"Training data:\", X_train.shape)\n",
    "print(\"Validation data:\", X_val.shape)\n",
    "print(\"Testing data:\", X_test.shape)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "8de7fd3d-4c6b-400c-9b37-5bedaf77acdb",
   "metadata": {},
   "source": [
    "# Data Standardization"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "88702449-2f7f-4b51-8070-cb113c068268",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[[ 4.38760868e-01 -1.56911928e+00  5.16704160e-01  1.06820708e+00\n",
      "   2.64426252e-01  9.69248821e-04 -8.30119122e-01  3.64292526e-01\n",
      "  -1.54874869e+00 -1.51021337e+00  1.72611330e+00  1.69145998e-01]\n",
      " [ 8.03161244e-01  9.98909145e-01 -5.34156488e-01  1.32319824e+00\n",
      "  -1.25932711e+00 -1.91593922e-01  1.20576345e+00  1.20068178e+00\n",
      "   1.37612539e+00  1.60540498e+00 -1.10910083e+00  6.91724135e-01]\n",
      " [ 7.90698833e-01 -8.01404679e-01  6.30121243e-01  1.45745415e+00\n",
      "   1.32646028e-01 -5.54001323e-01  3.54660751e-01 -3.04430708e-02\n",
      "  -1.55481018e+00 -2.81503795e-01 -6.77028894e-01 -9.74650740e-01]\n",
      " [ 1.29174052e-01  5.46247436e-01 -1.00548229e+00  9.98356014e-01\n",
      "  -1.10826347e+00 -4.78272968e-01  7.64617927e-01  1.66468181e+00\n",
      "   5.65895181e-01 -1.15456542e+00 -1.17326291e+00  1.22818835e+00]\n",
      " [ 1.12595824e+00  4.14754215e-01  8.23601846e-01 -1.34425859e+00\n",
      "   9.08620787e-01  1.86129715e-01 -1.39227708e+00 -3.92217226e-01\n",
      "   2.50029483e-01 -7.44936963e-01  4.68141504e-01 -7.00376945e-01]]\n"
     ]
    }
   ],
   "source": [
    "from sklearn.preprocessing import StandardScaler\n",
    "\n",
    "scaler = StandardScaler()\n",
    "\n",
    "X_train = scaler.fit_transform(X_train)\n",
    "X_val = scaler.transform(X_val)\n",
    "X_test = scaler.transform(X_test)\n",
    "\n",
    "print(X_train[:5])"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "6907344b-b9e9-4023-95fc-832f37a67774",
   "metadata": {},
   "source": [
    "# Deep Learning Model Building"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "1bd876ce-9f11-489a-884d-e9558a0512c4",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Requirement already satisfied: tensorflow in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (2.16.2)\n",
      "Requirement already satisfied: keras in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (3.15.1)\n",
      "Requirement already satisfied: absl-py>=1.0.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (2.5.1)\n",
      "Requirement already satisfied: astunparse>=1.6.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (1.6.3)\n",
      "Requirement already satisfied: flatbuffers>=23.5.26 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (25.12.19)\n",
      "Requirement already satisfied: gast!=0.5.0,!=0.5.1,!=0.5.2,>=0.2.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (0.7.0)\n",
      "Requirement already satisfied: google-pasta>=0.1.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (0.2.0)\n",
      "Requirement already satisfied: h5py>=3.10.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (3.16.0)\n",
      "Requirement already satisfied: libclang>=13.0.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (18.1.1)\n",
      "Requirement already satisfied: ml-dtypes~=0.3.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (0.3.2)\n",
      "Requirement already satisfied: opt-einsum>=2.3.2 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (3.4.0)\n",
      "Requirement already satisfied: packaging in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (26.3)\n",
      "Requirement already satisfied: protobuf!=4.21.0,!=4.21.1,!=4.21.2,!=4.21.3,!=4.21.4,!=4.21.5,<5.0.0dev,>=3.20.3 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (4.25.9)\n",
      "Requirement already satisfied: requests<3,>=2.21.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (2.34.2)\n",
      "Requirement already satisfied: setuptools in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (84.2.1)\n",
      "Requirement already satisfied: six>=1.12.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (1.17.0)\n",
      "Requirement already satisfied: termcolor>=1.1.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (3.3.0)\n",
      "Requirement already satisfied: typing-extensions>=3.6.6 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (4.16.0)\n",
      "Requirement already satisfied: wrapt>=1.11.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (2.5.2)\n",
      "Requirement already satisfied: grpcio<2.0,>=1.24.3 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (1.86.0)\n",
      "Requirement already satisfied: tensorboard<2.17,>=2.16 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (2.16.2)\n",
      "Requirement already satisfied: tensorflow-io-gcs-filesystem>=0.23.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (0.37.1)\n",
      "Requirement already satisfied: numpy<2.0.0,>=1.23.5 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow) (1.26.4)\n",
      "Requirement already satisfied: charset_normalizer<4,>=2 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow) (3.5.3)\n",
      "Requirement already satisfied: idna<4,>=2.5 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow) (3.20)\n",
      "Requirement already satisfied: urllib3<3,>=1.26 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow) (2.8.0)\n",
      "Requirement already satisfied: certifi>=2023.5.7 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow) (2026.11.20)\n",
      "Requirement already satisfied: markdown>=2.6.8 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorboard<2.17,>=2.16->tensorflow) (3.11.4)\n",
      "Requirement already satisfied: tensorboard-data-server<0.8.0,>=0.7.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorboard<2.17,>=2.16->tensorflow) (0.7.2)\n",
      "Requirement already satisfied: werkzeug>=1.0.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorboard<2.17,>=2.16->tensorflow) (3.1.9)\n",
      "Requirement already satisfied: rich in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from keras) (15.0.0)\n",
      "Requirement already satisfied: namex in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from keras) (0.1.0)\n",
      "Requirement already satisfied: optree in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from keras) (0.20.0)\n",
      "Requirement already satisfied: wheel<1.0,>=0.23.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from astunparse>=1.6.0->tensorflow) (0.48.0)\n",
      "Requirement already satisfied: markupsafe>=2.1.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from werkzeug>=1.0.1->tensorboard<2.17,>=2.16->tensorflow) (3.0.4)\n",
      "Requirement already satisfied: markdown-it-py>=2.2.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from rich->keras) (4.3.0)\n",
      "Requirement already satisfied: pygments<3.0.0,>=2.13.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from rich->keras) (2.21.0)\n",
      "Requirement already satisfied: mdurl~=0.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from markdown-it-py>=2.2.0->rich->keras) (0.1.2)\n",
      "Note: you may need to restart the kernel to use updated packages.\n"
     ]
    }
   ],
   "source": [
    "%pip install tensorflow keras"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "a191cc9c-e56b-4a66-b31b-fec57ae090f2",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Requirement already satisfied: tensorflow==2.16.2 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (2.16.2)\n",
      "Requirement already satisfied: numpy==1.26.4 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (1.26.4)\n",
      "Requirement already satisfied: pandas in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (3.0.6)\n",
      "Requirement already satisfied: matplotlib in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (3.11.2)\n",
      "Requirement already satisfied: scikit-learn in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (1.9.1)\n",
      "Requirement already satisfied: absl-py>=1.0.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (2.5.1)\n",
      "Requirement already satisfied: astunparse>=1.6.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (1.6.3)\n",
      "Requirement already satisfied: flatbuffers>=23.5.26 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (25.12.19)\n",
      "Requirement already satisfied: gast!=0.5.0,!=0.5.1,!=0.5.2,>=0.2.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (0.7.0)\n",
      "Requirement already satisfied: google-pasta>=0.1.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (0.2.0)\n",
      "Requirement already satisfied: h5py>=3.10.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (3.16.0)\n",
      "Requirement already satisfied: libclang>=13.0.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (18.1.1)\n",
      "Requirement already satisfied: ml-dtypes~=0.3.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (0.3.2)\n",
      "Requirement already satisfied: opt-einsum>=2.3.2 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (3.4.0)\n",
      "Requirement already satisfied: packaging in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (26.3)\n",
      "Requirement already satisfied: protobuf!=4.21.0,!=4.21.1,!=4.21.2,!=4.21.3,!=4.21.4,!=4.21.5,<5.0.0dev,>=3.20.3 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (4.25.9)\n",
      "Requirement already satisfied: requests<3,>=2.21.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (2.34.2)\n",
      "Requirement already satisfied: setuptools in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (84.2.1)\n",
      "Requirement already satisfied: six>=1.12.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (1.17.0)\n",
      "Requirement already satisfied: termcolor>=1.1.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (3.3.0)\n",
      "Requirement already satisfied: typing-extensions>=3.6.6 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (4.16.0)\n",
      "Requirement already satisfied: wrapt>=1.11.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (2.5.2)\n",
      "Requirement already satisfied: grpcio<2.0,>=1.24.3 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (1.86.0)\n",
      "Requirement already satisfied: tensorboard<2.17,>=2.16 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (2.16.2)\n",
      "Requirement already satisfied: keras>=3.0.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (3.15.1)\n",
      "Requirement already satisfied: tensorflow-io-gcs-filesystem>=0.23.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorflow==2.16.2) (0.37.1)\n",
      "Requirement already satisfied: charset_normalizer<4,>=2 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow==2.16.2) (3.5.3)\n",
      "Requirement already satisfied: idna<4,>=2.5 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow==2.16.2) (3.20)\n",
      "Requirement already satisfied: urllib3<3,>=1.26 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow==2.16.2) (2.8.0)\n",
      "Requirement already satisfied: certifi>=2023.5.7 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from requests<3,>=2.21.0->tensorflow==2.16.2) (2026.11.20)\n",
      "Requirement already satisfied: markdown>=2.6.8 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorboard<2.17,>=2.16->tensorflow==2.16.2) (3.11.4)\n",
      "Requirement already satisfied: tensorboard-data-server<0.8.0,>=0.7.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorboard<2.17,>=2.16->tensorflow==2.16.2) (0.7.2)\n",
      "Requirement already satisfied: werkzeug>=1.0.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from tensorboard<2.17,>=2.16->tensorflow==2.16.2) (3.1.9)\n",
      "Requirement already satisfied: python-dateutil>=2.8.2 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from pandas) (4.0.0)\n",
      "Requirement already satisfied: contourpy>=1.0.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from matplotlib) (1.3.3)\n",
      "Requirement already satisfied: cycler>=0.10 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from matplotlib) (0.12.1)\n",
      "Requirement already satisfied: fonttools>=4.28.2 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from matplotlib) (4.69.1)\n",
      "Requirement already satisfied: kiwisolver>=1.3.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from matplotlib) (1.5.1)\n",
      "Requirement already satisfied: pillow>=9 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from matplotlib) (13.0.0)\n",
      "Requirement already satisfied: pyparsing>=3 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from matplotlib) (3.3.3)\n",
      "Requirement already satisfied: scipy>=1.10.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from scikit-learn) (1.17.1)\n",
      "Requirement already satisfied: joblib>=1.4.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from scikit-learn) (1.6.0)\n",
      "Requirement already satisfied: narwhals>=2.0.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from scikit-learn) (2.30.0)\n",
      "Requirement already satisfied: threadpoolctl>=3.5.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from scikit-learn) (3.8.0)\n",
      "Requirement already satisfied: wheel<1.0,>=0.23.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from astunparse>=1.6.0->tensorflow==2.16.2) (0.48.0)\n",
      "Requirement already satisfied: cloudpickle>=3.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from joblib>=1.4.0->scikit-learn) (3.1.3)\n",
      "Requirement already satisfied: rich in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from keras>=3.0.0->tensorflow==2.16.2) (15.0.0)\n",
      "Requirement already satisfied: namex in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from keras>=3.0.0->tensorflow==2.16.2) (0.1.0)\n",
      "Requirement already satisfied: optree in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from keras>=3.0.0->tensorflow==2.16.2) (0.20.0)\n",
      "Requirement already satisfied: tzdata in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from python-dateutil>=2.8.2->pandas) (2026.6)\n",
      "Requirement already satisfied: markupsafe>=2.1.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from werkzeug>=1.0.1->tensorboard<2.17,>=2.16->tensorflow==2.16.2) (3.0.4)\n",
      "Requirement already satisfied: markdown-it-py>=2.2.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from rich->keras>=3.0.0->tensorflow==2.16.2) (4.3.0)\n",
      "Requirement already satisfied: pygments<3.0.0,>=2.13.0 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from rich->keras>=3.0.0->tensorflow==2.16.2) (2.21.0)\n",
      "Requirement already satisfied: mdurl~=0.1 in /opt/anaconda3/envs/cds230/lib/python3.11/site-packages (from markdown-it-py>=2.2.0->rich->keras>=3.0.0->tensorflow==2.16.2) (0.1.2)\n",
      "Note: you may need to restart the kernel to use updated packages.\n"
     ]
    }
   ],
   "source": [
    "%pip install tensorflow==2.16.2 numpy==1.26.4 pandas matplotlib scikit-learn"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 13,
   "id": "8d7e21f7-8be9-4e49-acc3-d7655494d701",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "TensorFlow: 2.16.2\n",
      "Keras: 3.15.1\n"
     ]
    }
   ],
   "source": [
    "import tensorflow as tf\n",
    "import keras\n",
    "\n",
    "print(\"TensorFlow:\", tf.__version__)\n",
    "print(\"Keras:\", keras.__version__)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "7a4c43e9-8591-41e3-8196-195cd2a42a3c",
   "metadata": {},
   "outputs": [],
   "source": [
    "from keras.models import Sequential\n",
    "\n",
    "model = Sequential()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 15,
   "id": "10109bc7-1fb3-4690-8ff7-4c99971af72a",
   "metadata": {},
   "outputs": [],
   "source": [
    "from keras.layers import Dense, Input\n",
    "\n",
    "# Adding the first hidden layer\n",
    "model.add(Input(shape=(12,)))\n",
    "model.add(Dense(32, activation='relu'))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 16,
   "id": "7e73ce4c-48b1-4174-8574-09a54d1b8f31",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Adding the second hidden layer\n",
    "model.add(Dense(16, activation='relu'))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 17,
   "id": "0b840d7d-3315-4cff-a560-b1011448a3bd",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Adding the output layer\n",
    "model.add(Dense(1, activation='sigmoid'))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 18,
   "id": "05863a6d-1902-4ee3-b8cf-2566552da10b",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\">Model: \"sequential\"</span>\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1mModel: \"sequential\"\u001b[0m\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓\n",
       "┃<span style=\"font-weight: bold\"> Layer (type)                    </span>┃<span style=\"font-weight: bold\"> Output Shape           </span>┃<span style=\"font-weight: bold\">       Param # </span>┃\n",
       "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩\n",
       "│ dense (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dense</span>)                   │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>)             │           <span style=\"color: #00af00; text-decoration-color: #00af00\">416</span> │\n",
       "├─────────────────────────────────┼────────────────────────┼───────────────┤\n",
       "│ dense_1 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dense</span>)                 │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">16</span>)             │           <span style=\"color: #00af00; text-decoration-color: #00af00\">528</span> │\n",
       "├─────────────────────────────────┼────────────────────────┼───────────────┤\n",
       "│ dense_2 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dense</span>)                 │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">1</span>)              │            <span style=\"color: #00af00; text-decoration-color: #00af00\">17</span> │\n",
       "└─────────────────────────────────┴────────────────────────┴───────────────┘\n",
       "</pre>\n"
      ],
      "text/plain": [
       "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓\n",
       "┃\u001b[1m \u001b[0m\u001b[1mLayer (type)                   \u001b[0m\u001b[1m \u001b[0m┃\u001b[1m \u001b[0m\u001b[1mOutput Shape          \u001b[0m\u001b[1m \u001b[0m┃\u001b[1m \u001b[0m\u001b[1m      Param #\u001b[0m\u001b[1m \u001b[0m┃\n",
       "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩\n",
       "│ dense (\u001b[38;5;33mDense\u001b[0m)                   │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m32\u001b[0m)             │           \u001b[38;5;34m416\u001b[0m │\n",
       "├─────────────────────────────────┼────────────────────────┼───────────────┤\n",
       "│ dense_1 (\u001b[38;5;33mDense\u001b[0m)                 │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m16\u001b[0m)             │           \u001b[38;5;34m528\u001b[0m │\n",
       "├─────────────────────────────────┼────────────────────────┼───────────────┤\n",
       "│ dense_2 (\u001b[38;5;33mDense\u001b[0m)                 │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m1\u001b[0m)              │            \u001b[38;5;34m17\u001b[0m │\n",
       "└─────────────────────────────────┴────────────────────────┴───────────────┘\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Total params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">961</span> (3.75 KB)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Total params: \u001b[0m\u001b[38;5;34m961\u001b[0m (3.75 KB)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Trainable params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">961</span> (3.75 KB)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Trainable params: \u001b[0m\u001b[38;5;34m961\u001b[0m (3.75 KB)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Non-trainable params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> (0.00 B)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Non-trainable params: \u001b[0m\u001b[38;5;34m0\u001b[0m (0.00 B)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "model.summary()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 19,
   "id": "c651a98a-fdbc-4c40-bc6a-0d23e65dce01",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Compile the model\n",
    "\n",
    "model.compile(\n",
    "    optimizer='adam',\n",
    "    loss='binary_crossentropy',\n",
    "    metrics=['accuracy']\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "f90e53c3-6f48-4af4-9ca0-60d5bb53a12c",
   "metadata": {},
   "source": [
    "# Model Training"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 20,
   "id": "ebf9957d-d8af-457a-ac74-a2574fbac98c",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Epoch 1/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m1s\u001b[0m 1ms/step - accuracy: 0.7128 - loss: 0.5516 - val_accuracy: 0.8144 - val_loss: 0.4240\n",
      "Epoch 2/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 649us/step - accuracy: 0.8292 - loss: 0.3688 - val_accuracy: 0.8306 - val_loss: 0.3604\n",
      "Epoch 3/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 620us/step - accuracy: 0.8539 - loss: 0.3197 - val_accuracy: 0.8481 - val_loss: 0.3202\n",
      "Epoch 4/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 615us/step - accuracy: 0.8789 - loss: 0.2763 - val_accuracy: 0.8712 - val_loss: 0.2768\n",
      "Epoch 5/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 627us/step - accuracy: 0.9000 - loss: 0.2367 - val_accuracy: 0.8894 - val_loss: 0.2422\n",
      "Epoch 6/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 614us/step - accuracy: 0.9150 - loss: 0.2057 - val_accuracy: 0.9013 - val_loss: 0.2116\n",
      "Epoch 7/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 625us/step - accuracy: 0.9231 - loss: 0.1845 - val_accuracy: 0.9150 - val_loss: 0.2041\n",
      "Epoch 8/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 762us/step - accuracy: 0.9291 - loss: 0.1688 - val_accuracy: 0.9231 - val_loss: 0.1852\n",
      "Epoch 9/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 650us/step - accuracy: 0.9353 - loss: 0.1569 - val_accuracy: 0.9294 - val_loss: 0.1791\n",
      "Epoch 10/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 740us/step - accuracy: 0.9369 - loss: 0.1480 - val_accuracy: 0.9256 - val_loss: 0.1766\n",
      "Epoch 11/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 650us/step - accuracy: 0.9427 - loss: 0.1401 - val_accuracy: 0.9262 - val_loss: 0.1757\n",
      "Epoch 12/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 654us/step - accuracy: 0.9428 - loss: 0.1358 - val_accuracy: 0.9300 - val_loss: 0.1582\n",
      "Epoch 13/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 626us/step - accuracy: 0.9452 - loss: 0.1291 - val_accuracy: 0.9306 - val_loss: 0.1619\n",
      "Epoch 14/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 607us/step - accuracy: 0.9480 - loss: 0.1261 - val_accuracy: 0.9325 - val_loss: 0.1560\n",
      "Epoch 15/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 663us/step - accuracy: 0.9500 - loss: 0.1208 - val_accuracy: 0.9381 - val_loss: 0.1558\n",
      "Epoch 16/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 657us/step - accuracy: 0.9506 - loss: 0.1164 - val_accuracy: 0.9325 - val_loss: 0.1582\n",
      "Epoch 17/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 627us/step - accuracy: 0.9536 - loss: 0.1139 - val_accuracy: 0.9400 - val_loss: 0.1503\n",
      "Epoch 18/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9542 - loss: 0.1103 - val_accuracy: 0.9388 - val_loss: 0.1481\n",
      "Epoch 19/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 609us/step - accuracy: 0.9559 - loss: 0.1070 - val_accuracy: 0.9413 - val_loss: 0.1422\n",
      "Epoch 20/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 607us/step - accuracy: 0.9564 - loss: 0.1034 - val_accuracy: 0.9425 - val_loss: 0.1415\n",
      "Epoch 21/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 628us/step - accuracy: 0.9552 - loss: 0.1035 - val_accuracy: 0.9431 - val_loss: 0.1390\n",
      "Epoch 22/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 611us/step - accuracy: 0.9584 - loss: 0.0988 - val_accuracy: 0.9362 - val_loss: 0.1393\n",
      "Epoch 23/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 614us/step - accuracy: 0.9616 - loss: 0.0969 - val_accuracy: 0.9494 - val_loss: 0.1422\n",
      "Epoch 24/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 611us/step - accuracy: 0.9622 - loss: 0.0950 - val_accuracy: 0.9481 - val_loss: 0.1339\n",
      "Epoch 25/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 648us/step - accuracy: 0.9636 - loss: 0.0927 - val_accuracy: 0.9456 - val_loss: 0.1343\n",
      "Epoch 26/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 611us/step - accuracy: 0.9606 - loss: 0.0917 - val_accuracy: 0.9469 - val_loss: 0.1329\n",
      "Epoch 27/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9617 - loss: 0.0896 - val_accuracy: 0.9488 - val_loss: 0.1304\n",
      "Epoch 28/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 613us/step - accuracy: 0.9647 - loss: 0.0866 - val_accuracy: 0.9513 - val_loss: 0.1302\n",
      "Epoch 29/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 647us/step - accuracy: 0.9663 - loss: 0.0843 - val_accuracy: 0.9463 - val_loss: 0.1331\n",
      "Epoch 30/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9644 - loss: 0.0833 - val_accuracy: 0.9513 - val_loss: 0.1303\n",
      "Epoch 31/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 623us/step - accuracy: 0.9664 - loss: 0.0819 - val_accuracy: 0.9506 - val_loss: 0.1256\n",
      "Epoch 32/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 614us/step - accuracy: 0.9675 - loss: 0.0802 - val_accuracy: 0.9531 - val_loss: 0.1250\n",
      "Epoch 33/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 620us/step - accuracy: 0.9694 - loss: 0.0774 - val_accuracy: 0.9519 - val_loss: 0.1304\n",
      "Epoch 34/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 609us/step - accuracy: 0.9689 - loss: 0.0764 - val_accuracy: 0.9456 - val_loss: 0.1337\n",
      "Epoch 35/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 618us/step - accuracy: 0.9708 - loss: 0.0748 - val_accuracy: 0.9531 - val_loss: 0.1224\n",
      "Epoch 36/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9686 - loss: 0.0734 - val_accuracy: 0.9494 - val_loss: 0.1247\n",
      "Epoch 37/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 616us/step - accuracy: 0.9705 - loss: 0.0726 - val_accuracy: 0.9513 - val_loss: 0.1282\n",
      "Epoch 38/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 602us/step - accuracy: 0.9733 - loss: 0.0695 - val_accuracy: 0.9456 - val_loss: 0.1351\n",
      "Epoch 39/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 601us/step - accuracy: 0.9717 - loss: 0.0698 - val_accuracy: 0.9494 - val_loss: 0.1181\n",
      "Epoch 40/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 603us/step - accuracy: 0.9727 - loss: 0.0696 - val_accuracy: 0.9544 - val_loss: 0.1172\n",
      "Epoch 41/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 617us/step - accuracy: 0.9731 - loss: 0.0654 - val_accuracy: 0.9494 - val_loss: 0.1298\n",
      "Epoch 42/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 611us/step - accuracy: 0.9734 - loss: 0.0663 - val_accuracy: 0.9519 - val_loss: 0.1198\n",
      "Epoch 43/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 686us/step - accuracy: 0.9744 - loss: 0.0649 - val_accuracy: 0.9519 - val_loss: 0.1232\n",
      "Epoch 44/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9742 - loss: 0.0641 - val_accuracy: 0.9525 - val_loss: 0.1216\n",
      "Epoch 45/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 619us/step - accuracy: 0.9737 - loss: 0.0627 - val_accuracy: 0.9550 - val_loss: 0.1191\n",
      "Epoch 46/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9759 - loss: 0.0605 - val_accuracy: 0.9519 - val_loss: 0.1227\n",
      "Epoch 47/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 618us/step - accuracy: 0.9767 - loss: 0.0615 - val_accuracy: 0.9563 - val_loss: 0.1191\n",
      "Epoch 48/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 619us/step - accuracy: 0.9761 - loss: 0.0603 - val_accuracy: 0.9544 - val_loss: 0.1158\n",
      "Epoch 49/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9797 - loss: 0.0588 - val_accuracy: 0.9544 - val_loss: 0.1175\n",
      "Epoch 50/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 617us/step - accuracy: 0.9769 - loss: 0.0588 - val_accuracy: 0.9519 - val_loss: 0.1191\n",
      "Epoch 51/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 627us/step - accuracy: 0.9766 - loss: 0.0582 - val_accuracy: 0.9513 - val_loss: 0.1189\n",
      "Epoch 52/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9792 - loss: 0.0556 - val_accuracy: 0.9488 - val_loss: 0.1204\n",
      "Epoch 53/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 616us/step - accuracy: 0.9786 - loss: 0.0562 - val_accuracy: 0.9550 - val_loss: 0.1119\n",
      "Epoch 54/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9780 - loss: 0.0555 - val_accuracy: 0.9538 - val_loss: 0.1208\n",
      "Epoch 55/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 623us/step - accuracy: 0.9803 - loss: 0.0522 - val_accuracy: 0.9538 - val_loss: 0.1226\n",
      "Epoch 56/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 720us/step - accuracy: 0.9823 - loss: 0.0530 - val_accuracy: 0.9506 - val_loss: 0.1240\n",
      "Epoch 57/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 646us/step - accuracy: 0.9794 - loss: 0.0530 - val_accuracy: 0.9531 - val_loss: 0.1187\n",
      "Epoch 58/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 643us/step - accuracy: 0.9784 - loss: 0.0522 - val_accuracy: 0.9538 - val_loss: 0.1228\n",
      "Epoch 59/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 647us/step - accuracy: 0.9830 - loss: 0.0497 - val_accuracy: 0.9506 - val_loss: 0.1282\n",
      "Epoch 60/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 625us/step - accuracy: 0.9811 - loss: 0.0508 - val_accuracy: 0.9538 - val_loss: 0.1283\n",
      "Epoch 61/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 637us/step - accuracy: 0.9827 - loss: 0.0499 - val_accuracy: 0.9544 - val_loss: 0.1199\n",
      "Epoch 62/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 620us/step - accuracy: 0.9808 - loss: 0.0504 - val_accuracy: 0.9538 - val_loss: 0.1237\n",
      "Epoch 63/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9819 - loss: 0.0483 - val_accuracy: 0.9550 - val_loss: 0.1177\n",
      "Epoch 64/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 632us/step - accuracy: 0.9830 - loss: 0.0460 - val_accuracy: 0.9550 - val_loss: 0.1236\n",
      "Epoch 65/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 635us/step - accuracy: 0.9833 - loss: 0.0466 - val_accuracy: 0.9563 - val_loss: 0.1113\n",
      "Epoch 66/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 625us/step - accuracy: 0.9837 - loss: 0.0477 - val_accuracy: 0.9550 - val_loss: 0.1155\n",
      "Epoch 67/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 628us/step - accuracy: 0.9820 - loss: 0.0486 - val_accuracy: 0.9569 - val_loss: 0.1205\n",
      "Epoch 68/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 639us/step - accuracy: 0.9841 - loss: 0.0444 - val_accuracy: 0.9544 - val_loss: 0.1175\n",
      "Epoch 69/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9858 - loss: 0.0436 - val_accuracy: 0.9588 - val_loss: 0.1209\n",
      "Epoch 70/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 676us/step - accuracy: 0.9852 - loss: 0.0426 - val_accuracy: 0.9556 - val_loss: 0.1169\n",
      "Epoch 71/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 614us/step - accuracy: 0.9836 - loss: 0.0440 - val_accuracy: 0.9563 - val_loss: 0.1187\n",
      "Epoch 72/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9842 - loss: 0.0430 - val_accuracy: 0.9569 - val_loss: 0.1243\n",
      "Epoch 73/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9850 - loss: 0.0430 - val_accuracy: 0.9556 - val_loss: 0.1174\n",
      "Epoch 74/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 632us/step - accuracy: 0.9858 - loss: 0.0415 - val_accuracy: 0.9588 - val_loss: 0.1200\n",
      "Epoch 75/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 623us/step - accuracy: 0.9856 - loss: 0.0418 - val_accuracy: 0.9569 - val_loss: 0.1217\n",
      "Epoch 76/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 723us/step - accuracy: 0.9848 - loss: 0.0412 - val_accuracy: 0.9575 - val_loss: 0.1195\n",
      "Epoch 77/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 622us/step - accuracy: 0.9864 - loss: 0.0404 - val_accuracy: 0.9569 - val_loss: 0.1228\n",
      "Epoch 78/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 627us/step - accuracy: 0.9855 - loss: 0.0409 - val_accuracy: 0.9538 - val_loss: 0.1270\n",
      "Epoch 79/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 623us/step - accuracy: 0.9866 - loss: 0.0397 - val_accuracy: 0.9531 - val_loss: 0.1241\n",
      "Epoch 80/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 615us/step - accuracy: 0.9862 - loss: 0.0392 - val_accuracy: 0.9606 - val_loss: 0.1166\n",
      "Epoch 81/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 630us/step - accuracy: 0.9859 - loss: 0.0384 - val_accuracy: 0.9581 - val_loss: 0.1231\n",
      "Epoch 82/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 622us/step - accuracy: 0.9873 - loss: 0.0374 - val_accuracy: 0.9581 - val_loss: 0.1198\n",
      "Epoch 83/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9861 - loss: 0.0381 - val_accuracy: 0.9581 - val_loss: 0.1206\n",
      "Epoch 84/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 625us/step - accuracy: 0.9852 - loss: 0.0394 - val_accuracy: 0.9544 - val_loss: 0.1234\n",
      "Epoch 85/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 636us/step - accuracy: 0.9883 - loss: 0.0365 - val_accuracy: 0.9563 - val_loss: 0.1200\n",
      "Epoch 86/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 630us/step - accuracy: 0.9872 - loss: 0.0366 - val_accuracy: 0.9569 - val_loss: 0.1221\n",
      "Epoch 87/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9881 - loss: 0.0359 - val_accuracy: 0.9600 - val_loss: 0.1212\n",
      "Epoch 88/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 617us/step - accuracy: 0.9884 - loss: 0.0348 - val_accuracy: 0.9556 - val_loss: 0.1247\n",
      "Epoch 89/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 626us/step - accuracy: 0.9886 - loss: 0.0356 - val_accuracy: 0.9569 - val_loss: 0.1262\n",
      "Epoch 90/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 611us/step - accuracy: 0.9872 - loss: 0.0364 - val_accuracy: 0.9588 - val_loss: 0.1321\n",
      "Epoch 91/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 667us/step - accuracy: 0.9878 - loss: 0.0352 - val_accuracy: 0.9581 - val_loss: 0.1220\n",
      "Epoch 92/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 644us/step - accuracy: 0.9889 - loss: 0.0340 - val_accuracy: 0.9594 - val_loss: 0.1273\n",
      "Epoch 93/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 619us/step - accuracy: 0.9884 - loss: 0.0327 - val_accuracy: 0.9581 - val_loss: 0.1232\n",
      "Epoch 94/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9878 - loss: 0.0332 - val_accuracy: 0.9531 - val_loss: 0.1337\n",
      "Epoch 95/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 662us/step - accuracy: 0.9889 - loss: 0.0326 - val_accuracy: 0.9575 - val_loss: 0.1229\n",
      "Epoch 96/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 649us/step - accuracy: 0.9897 - loss: 0.0330 - val_accuracy: 0.9575 - val_loss: 0.1279\n",
      "Epoch 97/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9900 - loss: 0.0313 - val_accuracy: 0.9581 - val_loss: 0.1295\n",
      "Epoch 98/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9909 - loss: 0.0299 - val_accuracy: 0.9581 - val_loss: 0.1263\n",
      "Epoch 99/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 638us/step - accuracy: 0.9880 - loss: 0.0317 - val_accuracy: 0.9556 - val_loss: 0.1392\n",
      "Epoch 100/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 659us/step - accuracy: 0.9919 - loss: 0.0286 - val_accuracy: 0.9575 - val_loss: 0.1249\n",
      "Epoch 101/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9916 - loss: 0.0293 - val_accuracy: 0.9575 - val_loss: 0.1299\n",
      "Epoch 102/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 628us/step - accuracy: 0.9895 - loss: 0.0300 - val_accuracy: 0.9550 - val_loss: 0.1356\n",
      "Epoch 103/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9916 - loss: 0.0293 - val_accuracy: 0.9575 - val_loss: 0.1327\n",
      "Epoch 104/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9892 - loss: 0.0300 - val_accuracy: 0.9581 - val_loss: 0.1277\n",
      "Epoch 105/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9911 - loss: 0.0288 - val_accuracy: 0.9550 - val_loss: 0.1463\n",
      "Epoch 106/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 622us/step - accuracy: 0.9905 - loss: 0.0273 - val_accuracy: 0.9494 - val_loss: 0.1522\n",
      "Epoch 107/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 639us/step - accuracy: 0.9900 - loss: 0.0286 - val_accuracy: 0.9556 - val_loss: 0.1371\n",
      "Epoch 108/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9898 - loss: 0.0290 - val_accuracy: 0.9569 - val_loss: 0.1331\n",
      "Epoch 109/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 644us/step - accuracy: 0.9908 - loss: 0.0275 - val_accuracy: 0.9569 - val_loss: 0.1445\n",
      "Epoch 110/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9925 - loss: 0.0283 - val_accuracy: 0.9588 - val_loss: 0.1289\n",
      "Epoch 111/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 641us/step - accuracy: 0.9925 - loss: 0.0270 - val_accuracy: 0.9556 - val_loss: 0.1350\n",
      "Epoch 112/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 751us/step - accuracy: 0.9911 - loss: 0.0278 - val_accuracy: 0.9569 - val_loss: 0.1441\n",
      "Epoch 113/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 643us/step - accuracy: 0.9922 - loss: 0.0268 - val_accuracy: 0.9606 - val_loss: 0.1355\n",
      "Epoch 114/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 601us/step - accuracy: 0.9914 - loss: 0.0274 - val_accuracy: 0.9581 - val_loss: 0.1371\n",
      "Epoch 115/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 635us/step - accuracy: 0.9928 - loss: 0.0248 - val_accuracy: 0.9581 - val_loss: 0.1348\n",
      "Epoch 116/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 635us/step - accuracy: 0.9936 - loss: 0.0246 - val_accuracy: 0.9581 - val_loss: 0.1346\n",
      "Epoch 117/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 616us/step - accuracy: 0.9908 - loss: 0.0266 - val_accuracy: 0.9563 - val_loss: 0.1441\n",
      "Epoch 118/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 625us/step - accuracy: 0.9936 - loss: 0.0238 - val_accuracy: 0.9600 - val_loss: 0.1360\n",
      "Epoch 119/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 628us/step - accuracy: 0.9928 - loss: 0.0263 - val_accuracy: 0.9569 - val_loss: 0.1436\n",
      "Epoch 120/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 648us/step - accuracy: 0.9922 - loss: 0.0252 - val_accuracy: 0.9575 - val_loss: 0.1453\n",
      "Epoch 121/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9930 - loss: 0.0244 - val_accuracy: 0.9550 - val_loss: 0.1540\n",
      "Epoch 122/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9942 - loss: 0.0236 - val_accuracy: 0.9556 - val_loss: 0.1508\n",
      "Epoch 123/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 620us/step - accuracy: 0.9919 - loss: 0.0238 - val_accuracy: 0.9563 - val_loss: 0.1474\n",
      "Epoch 124/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 627us/step - accuracy: 0.9939 - loss: 0.0235 - val_accuracy: 0.9563 - val_loss: 0.1469\n",
      "Epoch 125/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 637us/step - accuracy: 0.9917 - loss: 0.0255 - val_accuracy: 0.9588 - val_loss: 0.1394\n",
      "Epoch 126/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 624us/step - accuracy: 0.9930 - loss: 0.0240 - val_accuracy: 0.9556 - val_loss: 0.1396\n",
      "Epoch 127/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 655us/step - accuracy: 0.9941 - loss: 0.0233 - val_accuracy: 0.9594 - val_loss: 0.1405\n",
      "Epoch 128/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 648us/step - accuracy: 0.9927 - loss: 0.0237 - val_accuracy: 0.9531 - val_loss: 0.1527\n",
      "Epoch 129/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 641us/step - accuracy: 0.9925 - loss: 0.0235 - val_accuracy: 0.9588 - val_loss: 0.1411\n",
      "Epoch 130/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 647us/step - accuracy: 0.9936 - loss: 0.0224 - val_accuracy: 0.9581 - val_loss: 0.1436\n",
      "Epoch 131/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 680us/step - accuracy: 0.9928 - loss: 0.0223 - val_accuracy: 0.9575 - val_loss: 0.1493\n",
      "Epoch 132/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 637us/step - accuracy: 0.9941 - loss: 0.0226 - val_accuracy: 0.9556 - val_loss: 0.1571\n",
      "Epoch 133/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 638us/step - accuracy: 0.9934 - loss: 0.0223 - val_accuracy: 0.9606 - val_loss: 0.1399\n",
      "Epoch 134/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 617us/step - accuracy: 0.9945 - loss: 0.0213 - val_accuracy: 0.9588 - val_loss: 0.1472\n",
      "Epoch 135/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 615us/step - accuracy: 0.9923 - loss: 0.0231 - val_accuracy: 0.9550 - val_loss: 0.1564\n",
      "Epoch 136/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 638us/step - accuracy: 0.9952 - loss: 0.0203 - val_accuracy: 0.9588 - val_loss: 0.1514\n",
      "Epoch 137/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 632us/step - accuracy: 0.9945 - loss: 0.0209 - val_accuracy: 0.9588 - val_loss: 0.1473\n",
      "Epoch 138/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 628us/step - accuracy: 0.9942 - loss: 0.0211 - val_accuracy: 0.9550 - val_loss: 0.1547\n",
      "Epoch 139/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 622us/step - accuracy: 0.9930 - loss: 0.0214 - val_accuracy: 0.9550 - val_loss: 0.1494\n",
      "Epoch 140/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 746us/step - accuracy: 0.9933 - loss: 0.0225 - val_accuracy: 0.9600 - val_loss: 0.1495\n",
      "Epoch 141/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9941 - loss: 0.0198 - val_accuracy: 0.9594 - val_loss: 0.1463\n",
      "Epoch 142/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9945 - loss: 0.0195 - val_accuracy: 0.9569 - val_loss: 0.1454\n",
      "Epoch 143/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 635us/step - accuracy: 0.9953 - loss: 0.0195 - val_accuracy: 0.9594 - val_loss: 0.1555\n",
      "Epoch 144/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 621us/step - accuracy: 0.9941 - loss: 0.0201 - val_accuracy: 0.9581 - val_loss: 0.1453\n",
      "Epoch 145/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9945 - loss: 0.0188 - val_accuracy: 0.9594 - val_loss: 0.1503\n",
      "Epoch 146/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 630us/step - accuracy: 0.9947 - loss: 0.0186 - val_accuracy: 0.9575 - val_loss: 0.1572\n",
      "Epoch 147/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 676us/step - accuracy: 0.9945 - loss: 0.0195 - val_accuracy: 0.9613 - val_loss: 0.1475\n",
      "Epoch 148/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 618us/step - accuracy: 0.9950 - loss: 0.0194 - val_accuracy: 0.9606 - val_loss: 0.1474\n",
      "Epoch 149/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 639us/step - accuracy: 0.9959 - loss: 0.0172 - val_accuracy: 0.9563 - val_loss: 0.1524\n",
      "Epoch 150/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 697us/step - accuracy: 0.9955 - loss: 0.0181 - val_accuracy: 0.9594 - val_loss: 0.1515\n",
      "Epoch 151/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 652us/step - accuracy: 0.9953 - loss: 0.0182 - val_accuracy: 0.9619 - val_loss: 0.1524\n",
      "Epoch 152/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9945 - loss: 0.0194 - val_accuracy: 0.9600 - val_loss: 0.1511\n",
      "Epoch 153/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9962 - loss: 0.0174 - val_accuracy: 0.9600 - val_loss: 0.1562\n",
      "Epoch 154/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 636us/step - accuracy: 0.9950 - loss: 0.0184 - val_accuracy: 0.9569 - val_loss: 0.1551\n",
      "Epoch 155/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 654us/step - accuracy: 0.9961 - loss: 0.0169 - val_accuracy: 0.9606 - val_loss: 0.1447\n",
      "Epoch 156/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 645us/step - accuracy: 0.9962 - loss: 0.0159 - val_accuracy: 0.9575 - val_loss: 0.1493\n",
      "Epoch 157/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 623us/step - accuracy: 0.9959 - loss: 0.0165 - val_accuracy: 0.9556 - val_loss: 0.1637\n",
      "Epoch 158/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 639us/step - accuracy: 0.9955 - loss: 0.0174 - val_accuracy: 0.9594 - val_loss: 0.1582\n",
      "Epoch 159/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 635us/step - accuracy: 0.9950 - loss: 0.0180 - val_accuracy: 0.9613 - val_loss: 0.1534\n",
      "Epoch 160/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 627us/step - accuracy: 0.9953 - loss: 0.0160 - val_accuracy: 0.9581 - val_loss: 0.1493\n",
      "Epoch 161/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9955 - loss: 0.0165 - val_accuracy: 0.9581 - val_loss: 0.1566\n",
      "Epoch 162/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 623us/step - accuracy: 0.9962 - loss: 0.0170 - val_accuracy: 0.9581 - val_loss: 0.1631\n",
      "Epoch 163/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 646us/step - accuracy: 0.9953 - loss: 0.0163 - val_accuracy: 0.9631 - val_loss: 0.1600\n",
      "Epoch 164/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 634us/step - accuracy: 0.9964 - loss: 0.0157 - val_accuracy: 0.9600 - val_loss: 0.1577\n",
      "Epoch 165/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9981 - loss: 0.0136 - val_accuracy: 0.9588 - val_loss: 0.1587\n",
      "Epoch 166/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 756us/step - accuracy: 0.9962 - loss: 0.0141 - val_accuracy: 0.9538 - val_loss: 0.1772\n",
      "Epoch 167/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 644us/step - accuracy: 0.9939 - loss: 0.0175 - val_accuracy: 0.9613 - val_loss: 0.1546\n",
      "Epoch 168/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 630us/step - accuracy: 0.9945 - loss: 0.0160 - val_accuracy: 0.9556 - val_loss: 0.1697\n",
      "Epoch 169/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 642us/step - accuracy: 0.9964 - loss: 0.0156 - val_accuracy: 0.9575 - val_loss: 0.1666\n",
      "Epoch 170/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 738us/step - accuracy: 0.9958 - loss: 0.0155 - val_accuracy: 0.9544 - val_loss: 0.1695\n",
      "Epoch 171/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 658us/step - accuracy: 0.9959 - loss: 0.0150 - val_accuracy: 0.9575 - val_loss: 0.1643\n",
      "Epoch 172/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9966 - loss: 0.0143 - val_accuracy: 0.9569 - val_loss: 0.1644\n",
      "Epoch 173/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 638us/step - accuracy: 0.9981 - loss: 0.0133 - val_accuracy: 0.9519 - val_loss: 0.1889\n",
      "Epoch 174/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9955 - loss: 0.0154 - val_accuracy: 0.9563 - val_loss: 0.1800\n",
      "Epoch 175/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 618us/step - accuracy: 0.9962 - loss: 0.0148 - val_accuracy: 0.9575 - val_loss: 0.1824\n",
      "Epoch 176/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9970 - loss: 0.0128 - val_accuracy: 0.9575 - val_loss: 0.1585\n",
      "Epoch 177/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 634us/step - accuracy: 0.9966 - loss: 0.0141 - val_accuracy: 0.9606 - val_loss: 0.1721\n",
      "Epoch 178/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 650us/step - accuracy: 0.9978 - loss: 0.0131 - val_accuracy: 0.9575 - val_loss: 0.1779\n",
      "Epoch 179/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 636us/step - accuracy: 0.9955 - loss: 0.0160 - val_accuracy: 0.9581 - val_loss: 0.1649\n",
      "Epoch 180/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 664us/step - accuracy: 0.9970 - loss: 0.0128 - val_accuracy: 0.9594 - val_loss: 0.1679\n",
      "Epoch 181/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 642us/step - accuracy: 0.9970 - loss: 0.0128 - val_accuracy: 0.9581 - val_loss: 0.1552\n",
      "Epoch 182/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 645us/step - accuracy: 0.9967 - loss: 0.0123 - val_accuracy: 0.9575 - val_loss: 0.1774\n",
      "Epoch 183/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 642us/step - accuracy: 0.9962 - loss: 0.0131 - val_accuracy: 0.9600 - val_loss: 0.1706\n",
      "Epoch 184/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9978 - loss: 0.0118 - val_accuracy: 0.9575 - val_loss: 0.1728\n",
      "Epoch 185/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 648us/step - accuracy: 0.9977 - loss: 0.0129 - val_accuracy: 0.9606 - val_loss: 0.1722\n",
      "Epoch 186/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 607us/step - accuracy: 0.9984 - loss: 0.0105 - val_accuracy: 0.9550 - val_loss: 0.1784\n",
      "Epoch 187/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 642us/step - accuracy: 0.9980 - loss: 0.0120 - val_accuracy: 0.9581 - val_loss: 0.1770\n",
      "Epoch 188/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 637us/step - accuracy: 0.9961 - loss: 0.0144 - val_accuracy: 0.9556 - val_loss: 0.1949\n",
      "Epoch 189/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 625us/step - accuracy: 0.9955 - loss: 0.0146 - val_accuracy: 0.9606 - val_loss: 0.1683\n",
      "Epoch 190/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 640us/step - accuracy: 0.9975 - loss: 0.0116 - val_accuracy: 0.9575 - val_loss: 0.1803\n",
      "Epoch 191/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 638us/step - accuracy: 0.9961 - loss: 0.0141 - val_accuracy: 0.9606 - val_loss: 0.1744\n",
      "Epoch 192/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 631us/step - accuracy: 0.9984 - loss: 0.0112 - val_accuracy: 0.9588 - val_loss: 0.1788\n",
      "Epoch 193/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 744us/step - accuracy: 0.9981 - loss: 0.0101 - val_accuracy: 0.9588 - val_loss: 0.1719\n",
      "Epoch 194/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 633us/step - accuracy: 0.9989 - loss: 0.0100 - val_accuracy: 0.9506 - val_loss: 0.1931\n",
      "Epoch 195/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 670us/step - accuracy: 0.9967 - loss: 0.0116 - val_accuracy: 0.9600 - val_loss: 0.1805\n",
      "Epoch 196/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 625us/step - accuracy: 0.9973 - loss: 0.0117 - val_accuracy: 0.9563 - val_loss: 0.1773\n",
      "Epoch 197/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 629us/step - accuracy: 0.9958 - loss: 0.0134 - val_accuracy: 0.9575 - val_loss: 0.1777\n",
      "Epoch 198/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 637us/step - accuracy: 0.9973 - loss: 0.0114 - val_accuracy: 0.9544 - val_loss: 0.1910\n",
      "Epoch 199/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 668us/step - accuracy: 0.9966 - loss: 0.0126 - val_accuracy: 0.9600 - val_loss: 0.1811\n",
      "Epoch 200/200\n",
      "\u001b[1m200/200\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 642us/step - accuracy: 0.9973 - loss: 0.0113 - val_accuracy: 0.9575 - val_loss: 0.1765\n"
     ]
    }
   ],
   "source": [
    "# Train the model for 200 epochs\n",
    "\n",
    "history = model.fit(\n",
    "    X_train,\n",
    "    y_train,\n",
    "    epochs=200,\n",
    "    batch_size=32,\n",
    "    validation_data=(X_val, y_val)\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "08f055d4-e5cb-466d-986a-308efbdc5d22",
   "metadata": {},
   "source": [
    "# Model Performance"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 21,
   "id": "7974dfcc-0aa8-425b-9f30-a533aa32ecae",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAAAkAAAAHGCAYAAACcmzRuAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvgI3uAAAAAAlwSFlzAAAPYQAAD2EBqD+naQAAfbpJREFUeJzt3Qd0FNXbBvAnPaH33nvvAgKKCAooiChFxYYVxYoV9bMrdsTOXwQVsQCiIE1UiqD03ov0XhJagNT9znMns9lNI4Eks5s8v3NykszOzs7Olnnnve+9N8DlcrkgIiIiko8EOr0DIiIiIrlNAZCIiIjkOwqAREREJN9RACQiIiL5jgIgERERyXcUAImIiEi+owBIRERE8h0FQCIiIpLvKAASkVyzbNkyfPjhh4iJicnyfefOnYvPP/88R/ZLRPKfAI0ELZK/LFy4EIsXL0ZAQAAGDRqEsLCwVOtMnDgRe/fuRenSpTFgwIBse+y33noLQ4cORVRUFIoVK5al+z700EP47rvvcPz48UzfZ82aNZg9ezbq1KmDa6655gL2WETyqmCnd0BEcte0adPwxhtvmL8rVKiAvn37et1+4sQJ3HbbbTh37hyaNm2arQFQbnv++ecxdepUlCpVCvv27UNoaKjTuyQiPkJNYCL5VL169fD111+nWv7DDz+Y39WqVYM/279/P2bMmIE77rgDR48exa+//ur0LomID1EGSCSfYmDwwgsv4MCBAyhfvrx7+ZgxY9C7d29s2LAh3fsuX74cK1euBOdSbt68OVq1apVqncTERPz555/Yvn07atasiS5dumS4Pzt27MCCBQtw+vRp1KpVC1deeSWCgoIu+PmNHj3aNO+x5mjz5s348ssv0a9fv3TXX7p0qWkyY5aobdu2qF27dqbXiYuLw6effop27dqhdevWXvf56aefzPPo06ePexlrmerWrWueI7e5YsUKk23jNrk+XxMKDg42zZAdO3ZEuXLlsrTfo0aNQsmSJc1rmdLvv/+OrVu3YvDgwaYpVCQ/UgZIJJ+68cYbUbBgQVNXY9u4cSOWLFmCgQMHpnmfkydPonv37rj88ssxc+ZMzJo1C1dccQWuvvpq03RmY41P+/btTcDB4mUGBz169EBsbGyqbTJ4uP/++02dDrNPPKHfd999aNasGXbv3n1Bz42BGQOgm2++2dQaPfjgg/jrr79MkJXSzp070aZNG1x11VWmuYxB23XXXYenn3460+uwqPvxxx83xyOl4cOH45NPPvFaxjqo8ePH4+677zbNdH/88Yf7vgx++Hj8WbdunQngqlSpYgKarOw3C85vvfXWVDVTfA1uv/1283gKfiRfYxG0iOQfzz//vIsf/T179rjuueceV4MGDdy3PfXUU67KlSu7EhISXE2bNjU/nm6//XZXWFiYa8WKFe5lq1evdkVERLhuueUW97IBAwa4Chcu7Nq0aZN72Z9//umqUKGCeeyoqCivxwwODnbNnTvXvezUqVOuli1butq1a+deNnjwYFfRokUz9RxnzZplHmf58uXm/3PnzrlKlSplnrunuLg48/xr1apljoctMTHR9ccff2R6He4vH++1115LtS9t2rRxdezY0WsZn0f58uVdY8aMcS87cOBAus/nzTffdIWHh7v27duX6X3i68J9Gj58uNe2vv/+e7P8119/Pc9RFMnbFACJ5OMAaMGCBebvJUuWuOLj413lypVzBwkpA6ATJ064goKCXAMHDky1zUGDBrkCAwNdR48eda/30EMPpVqva9euXgHQmTNnTPB06623plr3p59+MuuuW7cuywFQ3759TeDh6emnnzYBGJ+njUEAH4NBQXoys86FBEB16tRJd3t8bX788UfXxx9/bAKYZ555xmx/ypQpmd4n6tChg6tu3bpeyy677DJX2bJlTRAlkp+pBkgkH2MzFWtGWAx96NAhHDx4EHfeeWea67KOJiEhwdT8pMRlrPlhExprUbgea1pS4jLWn9hYZ3T27FlER0ebZiJelBF/281fmzZtQsOGDTP9nFjwPHnyZHTt2tU0H3k2tbEwmr3g2FRErGOilHU7njKzzoVo0qRJmsvZhMVmM9YTsU6oQIEC7masw4cPZ2mf2PR3yy23mOa/zp07mya1+fPnm8dgfZFIfqZPgEg+x2Lo999/H7t27UKHDh1MAXJaGNRQWidOexnXYSBEaRUwp7wvgxI6deoUtm3blmr9Rx99NMu90b755huUKFECNWrUMHUynhgwsJbGDoAyek62zKxjP1f7uXtigBceHp5qOQuUU2K91LvvvovPPvsMDzzwgNfYTXxedoCYmX0iFl6zNonbYwDE33TXXXdleD+R/EABkEg+x4LYF1980WRGvvrqq3TXY2DEollmeVKye4wxm8QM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BkhERMT3AiB2ey9SpIj5m0EQm75shQsXRlRUUnduybTE6CPW74AQILyojpyIiIivBUCeLr/8csyePRsfffQRxo4diy+//NJMiCpZExB91PyODy/OrnU6fCIiIr5WBN2lSxdER0ebvytVqoTPP/8cL7/8spka44477kDv3r1zYj/ztKBzVgDkUv2PiIiIbwZAzZo18/r/tttuMz9yYRISXQiPjQJCgIBC6gEmIiLik01gn332GV566aWc2Zt86MTZOBRP6gIfrFGgRUREfDMA4rQXe/bsyZm9yacToZZKGgQxsFAZp3dHREQkX8hyANS9e3fMnz8fGzduzJk9yo/TYCBpDKCCJZ3eHRERkXwh+EIGQuToz02aNDE9vkqX9p664YYbbsBdd92VnfuY5zNAmgdMRETExwOgYsWK4brrrkv39lKlVMib1VGg62oeMBEREd8OgDp16mR+JPvmASuhecBERET8ZyBEyeZ5wDQTvIiIiG9mgL7//nsz8nN6ODnqww8/fLH7lW+cPHU6eR6wAiqCFhER8ckAqEaNGqlmfOfI0DNmzMDp06fRoEGD7Ny/PC/htDUPWEJAMII0D5iIiIhvBkBt27Y1Pym99tpraNeunZkQNasOHDiAsLAwlChRIlPru1wuHD58GKGhoShevHiq2/77779U9+HErReybznNlTQPWFxYCQRpHjARERH/qgEKDg7GNddcg7lz52b6PitXrjQZozp16qB8+fK4+uqrceSIlRHJaCTqMmXKmG741apVM/f9888/vbJRtWvXNoXa3bp1c//88ccf8EVBZ6wAKDFCzV8iIiJ+WQS9atUqBAZmbpNnz5413emZNYqKijIZHf6+8847MwyYBg8ejA8++ACHDh1CZGSkCZo49lBsbKzXuhMmTMC2bdvcP1zHFwXHRFp/FNTwASIiIj7bBDZz5kz8+OOPXss4MOK6detMoDF8+PBMbee3337D/v378eabb5rsUdGiRfHCCy/g+uuvx+7du1GlSpVU99m5c6f5zXUoKCgIvXr1wqeffopjx46ZLJLtzJkz2LdvHypUqIAAH21aiktIRIE4ayLUoMKaBkNERMRnM0CJiYmIj4/3+mEg0rNnT6xevRrVq1fP1HaWLl2KmjVrmuYsW4cOHczvZcuWpXkfZnvY9PX444+bbNM///yDV199FbfffrtX8GNP2cGZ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GiARERFnKAByMAOkyVBFREScoQDIAfEJiea3msBEREScoQDIyQyQJkMVERFxhAIgB2uANBmqiIiIMxQAOZgBCgkKcOLhRURE8j0FQA5QDZCIiIizFAA52g1eGSAREZF8ORL09u3bMW/ePISHh+Pqq69GyZIlz3ufpUuXYsOGDQgNDcUll1yCWrVqZct2c38gRMWfIiIiTnD0DPzll1+iUaNGmDx5Mr744gsTyCxcuDDd9ePj49GrVy90794ds2fPxsSJE9G4cWO8/PLLF7VdpzJAqgESERHJZxmg/fv34+GHH8aIESNw//33m2W33347Bg4ciE2bNqV5HwY9U6ZMwbp169CwYUN3sMP7P/744yhatOgFbTe3xWkcIBERkfyZAWJ2Jjg4GHfccYd72eDBg7F582asWrUqzftwfSpWrJh7WfHixRESEnJR281tqgESERHJpxkg1vBUq1bN1OjY6tev776tWbNmqe5z5ZVX4rHHHsP111+PG2+8EdHR0fj5558xcuRIk/250O3GxMSYH9vJkyeRk1QDJCIikk8zQKdOnfLK5FCRIkUQFBSUbgDicrnMfY4dO4b169ebn7i4OBQoUOCitjts2DATQNk/lStXRk5SDZCIiEg+zQBFRESYYMUTMzoJCQleAY2nH374wQQrDHxq1qxpljEDdNNNN6F58+aoXbv2BW136NChGDJkiPt/Bko5GQSpBkhERCSfZoAYrOzevdsEJp5d1+3b0rJ48WLUqVPHHfxQt27dTO+wZcuWXfB2w8LCTJbI8ycnqQZIREQknwZAPXr0MJmWadOmuZeNHTsW5cqVM2P7UGxsLD755BN3763q1atj586diIyMdN9n+fLl5neNGjUyvV2nqQZIREQknzaBMZPz1FNPmd5agwYNMkHNmDFjTDOX3dvrzJkzpks7l9erVw933303/ve//6FDhw4YMGCAadpiN/g+ffqgTZs2md6u05QBEhERcZajEcFbb72FTp06mfF9ypYta0Z4btq0qVfTFLuw2724ChcujJUrV2L8+PHYuHGjGQn6m2++wTXXXJOl7TrNrgEK1mSoIiIijghwsWuVeGETGnuDnThxIkfqgW75chH+/e8YRtzUDL2aVdTRFxERyeXztyajcrAGKFhzgYmIiDhCAZCDNUBBmg1eRETEEQqAHBCfVAOkyVBFREScoQDI0W7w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aZKpj9mxY4cJjOi7774zyzKrZMmSiIqK8lrGOiDPGqDseBxibVFkZGSq5Xz8lIXSTlBbjCPjAKkbvIhIrmG2g81QTvx4ZFoyY+DAgabomc1S27Ztwz333OO+jQMVsrjYDkpo4sSJWdp+hw4dTNPWBo+xehjweMrM4zBDExISkmGWho/FIMpzfKFp06aZguo2bdrAacoA5SLVAImISEYqVKiA7t27Y/jw4aaXVoMGDdy3devWzfQUu//++03TFHtizZs3L0sHlIHHDTfcgGuuuQZDhgzB8ePH8b///c+rmSozj8NsVYsWLcx+Hjp0yGSW2AvME+/L3m3XXnstnnzySdML7O233zaPy6Y+pykDlIuKFwhF+1ol0ahi8hgIIiIinhgscEDB5557zms5u6AvXLjQjMfD7ufMsDCjwnXTG4wwrcEJv//+exOErFixwjR9/fPPP6Younz58pl+HBo/fjyaNWtmAiSOB5TWY40ZM8YM8sjxfbZv346vvvrKBEE2Nu/xPilrgDieEOuHclIAu4Ll6CP4IY59wIGa2C5apEgRp3dHREQyiU0ybHapXr16hgMESt58jbNy/lYGSERERPIdBUAiIiKS7ygAEhERkXxHAZCIiIjkOwqAREREJN9RACQiInmOOjjnXa5s6ryuAEhERPIMjk5MZ86ccXpXJIfYr639Wl8ojQQtIiJ5BmcUtyfvJM5G7jnxp/h35ufMmTPmteVrbM8e75cB0L59+/Dwww+bESQ5mBFHg+QMuOkNXsXhuh988MFUy/nm5pwpnNH2QrYrIiJ5B2cbp6zOXi7+gcGP/Rr7ZQCUkJBg5iLhk1i9erWZHbZ3794muhs1alSa97n33nvNTLmerrvuOhw5csQd/FzIdkVEJO/gRTGndeCUDHFxcU7vjmQjNntdbObH8akwpk+fbiZI43DW9nwf48aNwx133IEDBw6gdOnS593G/v37UaVKFXz22We47777sm27mgpDRETE//jFVBicfI0BiudkZ507dzYZnMWLF2dqG19//bVp1rr55puzdbsiIiKStznWBMZsjOeMsVSqVCmTujx48OB578/E1ejRo3HTTTehcOHCF7XdmJgY8+MZQYqIiEje5VO9wOxK/cy0ys2dOxf//fefad662O0OGzYMr7zySqrlCoRERET8h33ezkwc4VgAVLZsWRPEeDp69KjZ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C35vcjqka6+91ny3fPTRR5n6zmVdUcqplXzdH3/8YWot+RlM6csvvzTLGzVqhCZNmpjvYV/jcrmwfPlyr/cgX5/69eujQIECXq8P1121alWm17lYCoByAb9YUhbH2v/705dOet58801TlPjkk0+6l7H49JdffsH+/ftNARvfzFOmTMHQoUPhDy655BJTPMl955ftCy+8gDvvvBOLFi1yF2lympa0Xld/fE05vx4DPRZye3rqqadMISm/cHgcOMngDTfcYAo1/Y39umT0mmVmHX/CCaHnzJmD5557ziugGzNmDA4fPmwCAga0/Hw+8MAD8AcshOXnkvvNQu+RI0fisccew2+//Xbe71x+ZvnZ9bfPJovdW7Vq5bWcgQ8vovnZ5Pcsj0uvXr187vm9//77WL16NZ5++uksnRNz47ypACgXsMKfV5Wezp49a36HhobCn/EL9tVXX8W4cePQoEED93L2Jrn++uu9en898sgj+PHHH+EPunbtanov2PgFy14yEyZMMP/bvTbSel397TVloDd37tw0rzDvuOMO9xD1DH7eeecdkyXhF5q/ycxrlpde119//RUPPvggPvvsM3To0MG9nM+DwbzdY4o9i5599llMmjTJLwLbyy67zGQGbMzSXn755V7fLXnlO5cXH5MnT07zszlgwAB370RmSYYPH24uUhYsWABfMXbsWBN8f/PNN149FjPz+uTGa6gAKBfwRLpv3z6vZfyfX0DsnumvRo8ejcGDB5vgp3fv3uddn0ERrzrj4+Phj7j/9uvILx5ejaT1uvrbEAd8HflcPAPW9NjdpFM+b39gB7QZvWaZWccfMNt60003YcSIEbjvvvsy9bryc8nPp79/NjP6zmU38fSGRvBFDCA49yWDnfPh0BU8p/jKZ3PcuHGmSZ3ZRr4XPaX3+pDnZ/F861wsBUC54KqrrsLs2bO9xlNhVM8xZQoVKgR/9PXXX5uU+XfffWfqB1JKOXYMzZo1y6Rp05rg1tek3P8jR46YVDPb2j1fV8+0O+uCpk2bZpb7C+4zX0tmelJeVbFeK+VUgXwN7Yyev+GYMqxDYHBg4zgsHHPFfs0ys46vmzp1Kvr164cPPvggzWat9D6bHKuFYzz5upT7z/fpv//+m+qzyc8i39+e37n+8hp6Nn/xtWT21RMzI57Pza4V4ufV8zg45YcffsBdd91lLq7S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",
      "text/plain": [
       "<Figure size 640x480 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "plt.plot(history.history['accuracy'])\n",
    "plt.plot(history.history['val_accuracy'])\n",
    "plt.title('Model Accuracy')\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Accuracy')\n",
    "plt.legend(['Training', 'Validation'])\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 22,
   "id": "a24eca5e-6a98-4847-9b63-7c1c9648402c",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 640x480 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "plt.plot(history.history['loss'])\n",
    "plt.plot(history.history['val_loss'])\n",
    "plt.title('Model Loss')\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Loss')\n",
    "plt.legend(['Training', 'Validation'])\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "3d70022f-e420-4cc8-8e27-d70219550b38",
   "metadata": {},
   "source": [
    "The training accuracy increased throughout the training process, while the validation accuracy stayed around 96%. The validation loss started to increase after several epochs, which suggests some overfitting."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "3f3568b4-7215-4237-9730-cb9bf6652ff3",
   "metadata": {},
   "source": [
    "# Model Evaluation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 23,
   "id": "e884d087-1a16-4c9b-83b9-dbdcca3b7cea",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\u001b[1m63/63\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 576us/step - accuracy: 0.9490 - loss: 0.1941\n",
      "Test Loss: 0.19407996535301208\n",
      "Test Accuracy: 0.9490000009536743\n"
     ]
    }
   ],
   "source": [
    "test_loss, test_accuracy = model.evaluate(X_test, y_test)\n",
    "\n",
    "print(\"Test Loss:\", test_loss)\n",
    "print(\"Test Accuracy:\", test_accuracy)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "321a0dca-61e6-47b0-ad03-bae7c88d120b",
   "metadata": {},
   "source": [
    "# Prediction"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 24,
   "id": "2f89949b-7baa-4523-a11c-fadcd7456fd8",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\u001b[1m63/63\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 628us/step\n",
      "[[0]\n",
      " [0]\n",
      " [0]\n",
      " [1]\n",
      " [0]\n",
      " [1]\n",
      " [1]\n",
      " [0]\n",
      " [0]\n",
      " [1]]\n"
     ]
    }
   ],
   "source": [
    "y_pred = model.predict(X_test)\n",
    "y_pred = (y_pred >= 0.5).astype(int)\n",
    "\n",
    "print(y_pred[:10])"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "93f62c8d-d095-4a44-bb93-7760621d70e3",
   "metadata": {},
   "source": [
    "# Confusion Matrix"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 25,
   "id": "cb901b4f-1f65-45a7-9b45-d3d5d7d6e11b",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 640x480 with 2 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "from sklearn.metrics import confusion_matrix\n",
    "from sklearn.metrics import ConfusionMatrixDisplay\n",
    "\n",
    "cm = confusion_matrix(y_test, y_pred.ravel())\n",
    "\n",
    "disp = ConfusionMatrixDisplay(confusion_matrix=cm)\n",
    "disp.plot()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "3a45fedc-9d5b-4baa-9d5d-d1423dd83898",
   "metadata": {},
   "source": [
    "# Conclusion\n",
    "\n",
    "In this lab, I used a deep learning model to predict electrical grid stability. The model achieved a test accuracy of 94.9% and correctly classified 1,898 out of 2,000 test samples. The training and validation graphs showed some overfitting, but the overall test performance was still good. The results show that deep learning can be useful for predicting whether an electrical grid is stable or unstable."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python (CDS230)",
   "language": "python",
   "name": "cds230"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.11.18"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
